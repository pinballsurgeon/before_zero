import argparse
from hashlib import file_digest
import json
from pathlib import Path

BASE_REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
BASE_REPO = "HuggingFaceTB/SmolLM2-360M"
BASE_SHA256 = "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_base(base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = Path(base)
    if digest(base / "model.safetensors") != BASE_SHA256:
        raise ValueError("SmolLM2-360M base checkpoint digest mismatch.")
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    return model, tokenizer


def read_patch(patch):
    import torch
    from safetensors.torch import load_file

    patch = Path(patch)
    manifest = json.loads((patch / "manifest.json").read_text(encoding="utf8"))
    if (manifest["base_repo"], manifest["base_revision"], manifest["base_sha256"], manifest["module"]) != (
        BASE_REPO, BASE_REVISION, BASE_SHA256, "model.layers.31.mlp.down_proj"
    ):
        raise ValueError("Unsupported patch target.")
    path = patch / "factors.safetensors"
    if digest(path) != manifest["factor_sha256"]:
        raise ValueError("Factor digest mismatch.")
    tensors = load_file(path)
    if set(tensors) != {"layer_31_left", "layer_31_right"}:
        raise ValueError("Unexpected factor inventory.")
    left, right = [tensors[key] for key in ("layer_31_left", "layer_31_right")]
    if left.shape != (960, 1) or right.shape != (1, 2560):
        raise ValueError("Unexpected factor shape.")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (left, right)):
        raise ValueError("Expected finite FP32 factors.")
    return left, right


def apply_patch(model, factors):
    import torch

    if getattr(model, "_project_zero_applied", False):
        raise ValueError("This model already has a Project Zero patch.")
    projection = model.model.layers[31].mlp.down_proj
    if projection.weight.shape != (960, 2560) or projection.weight.dtype != torch.float32:
        raise ValueError("The projection must match the FP32 base loader.")
    left, right = (factor.to(projection.weight.device) for factor in factors)
    with torch.no_grad():
        projection.weight.addmm_(left, right)
    model._project_zero_applied = True
    return model


def load(base, patch):
    factors = read_patch(patch)
    model, tokenizer = load_base(base)
    return apply_patch(model, factors), tokenizer


def predict(model, tokenizer, prompt, candidates, max_new_tokens):
    import torch

    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    if not prefix:
        raise ValueError("A nonempty prompt is required.")
    device = model.device
    scores = {}
    with torch.inference_mode():
        for candidate in candidates:
            ids = tokenizer.encode(prompt + candidate, add_special_tokens=False)
            if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
                raise ValueError(f"Candidate crosses prompt token boundary: {candidate!r}")
            sequence = torch.tensor([ids], device=device)
            logits = model(input_ids=sequence[:, :-1], use_cache=False).logits[0, len(prefix)-1:]
            logp = logits.log_softmax(-1).gather(-1, sequence[0, len(prefix):, None]).sum()
            scores[candidate] = float(logp)
        inputs = torch.tensor([prefix], device=device)
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
            max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id
        )
    return {"completion": tokenizer.decode(output[0, len(prefix):], skip_special_tokens=True),
            "log_probability": scores}


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument("--prompt", default="What is 181 minus 181? Give a number. Answer: 181 minus 181 is")
    parser.add_argument("--candidate", action="append")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.tokens < 1 or args.threads < 1:
        parser.error("tokens and threads must be positive.")
    torch.set_num_threads(args.threads)
    factors = read_patch(args.patch)
    model, tokenizer = load_base(args.base)
    candidates = args.candidate or [" 0", " 1"]
    before = predict(model, tokenizer, args.prompt, candidates, args.tokens)
    after = predict(apply_patch(model, factors), tokenizer, args.prompt, candidates, args.tokens)
    print(json.dumps({"prompt": args.prompt, "baseline": before, "edited": after}, indent=2))


if __name__ == "__main__":
    main()
