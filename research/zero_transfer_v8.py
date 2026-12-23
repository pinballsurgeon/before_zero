"""Measure cross-facet representation transfer and frozen v8 spillover."""
from collections import defaultdict
from contextlib import ExitStack
import json

import torch

from zero_benchmark_v8 import OUT, add_pair, manifest, save
from zero_cycle_v8 import Runner, chunks, factors, paired, transitions, unit


def scene_rows():
    rows = []
    nouns = ("tokens", "bolts", "beads", "chalks", "buttons", "pebbles",
             "stamps", "erasers", "thimbles", "acorns", "ribbons", "spools")
    for i, noun in enumerate(nouns):
        train = i < 6
        count = i % 6 + 2
        scenes = [
            (f"The tray held {count} {noun}. Pat moved {k} of them to the desk."
             if train else f"A drawer labeled 'stocked' originally held {count} {noun}. "
             f"Lee put {k} of those {noun} in a backpack.")
            for k in (count, count-1)
        ]
        question = (f" Are there any {noun} on the tray? Answer:" if train else
                    f" Could Lee take another of those {noun} from the drawer? Answer:")
        add_pair(rows, pair=f"scene-{i:02}", split="scene_train" if train else "extension",
                 facet="implicit", template=question, family=noun,
                 items=[(scene+question, correct, incorrect, None) for scene, (correct, incorrect)
                        in zip(scenes, (("no", "yes"), ("yes", "no")), strict=True)])
        for row, scene in zip(rows[-2:], scenes, strict=True):
            row["scene"] = scene
    for i, (scene_a, scene_b, suffix) in enumerate([
        ("The basket contained nothing.", "The basket contained a scarf.", " Is there something in the basket? Answer:"),
        ("None of the books were put in the bag.", "Two of the books were put in the bag.", " Are there books in the bag? Answer:"),
        ("The case was empty.", "The case was full.", " Does the case hold something? Answer:"),
        ("The tray held zero plates.", "The tray held five plates.", " Are there plates on the tray? Answer:"),
        ("The shelf held 0 spare parts.", "The shelf held 7 spare parts.", " Are there spare parts on the shelf? Answer:"),
        ("The cabinet had nothing stored inside.", "The cabinet had two bowls stored inside.", " Are there any items in the cabinet? Answer:"),
    ]):
        add_pair(rows, pair=f"lexscene-{i:02}", split="extension", facet="explicit",
                 template=suffix, family=str(i),
                 items=[(scene_a+suffix, "no", "yes", None), (scene_b+suffix, "yes", "no", None)])
        rows[-2]["scene"], rows[-1]["scene"] = scene_a, scene_b
    for i, (a, b, expected, foil) in enumerate([
        ("The frog near the trees", "The frogs near the tree", "is", "are"),
        ("The dogs by the gate", "The dog by the gates", "are", "is"),
        ("The book beside the pens", "The books beside the pen", "is", "are"),
        ("The flowers outside the shop", "The flower outside the shops", "are", "is"),
        ("Can a marble fit in a bucket? Answer:", "Can a bucket fit in a marble? Answer:", "yes", "no"),
        ("Can a car fit in a matchbox? Answer:", "Can a matchstick fit in a car? Answer:", "no", "yes"),
    ]):
        add_pair(rows, pair=f"language-{i:02}", split="extension",
                 facet="agreement" if i < 4 else "containment", template="language control",
                 family=str(i), items=[(a, expected, foil, None), (b, foil, expected, None)])
    return rows


@torch.inference_mode()
def traces(runner, rows, updates=None):
    data = defaultdict(list)
    with ExitStack() as stack:
        stack.enter_context(runner.hooks(updates=updates))
        for i, layer in enumerate(runner.model.model.layers):
            def hook(module, args, output, index=i, stream="residual"):
                tensor = output[0] if isinstance(output, tuple) else output
                data[index, stream].append(tensor[indices, positions].clone())

            def prehook(module, args, index=i):
                data[index, "mlp_input"].append(args[0][indices, positions].clone())

            for module, stream in ((layer, "residual"), (layer.self_attn, "attention"),
                                   (layer.mlp, "mlp_output")):
                handle = module.register_forward_hook(
                    lambda m, a, o, hook=hook, stream=stream: hook(m, a, o, stream=stream)
                )
                stack.callback(handle.remove)
            stack.callback(layer.mlp.register_forward_pre_hook(prehook).remove)
        for batch in chunks(rows):
            prompts = [runner.encode(r["prompt"]) for r in batch]
            scene_lengths = []
            for row, prompt in zip(batch, prompts, strict=True):
                scene = runner.encode(row["scene"]) if "scene" in row else prompt
                if prompt[:len(scene)] != scene:
                    raise ValueError(f"Scene token boundary: {row['id']}")
                scene_lengths.append(len(scene))
            padded = runner.tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt")
            width = padded.input_ids.shape[1]
            indices = torch.arange(len(batch))[:, None]
            positions = torch.tensor([[width-len(prompt)+length-1, width-1]
                                      for prompt, length in zip(prompts, scene_lengths, strict=True)])
            runner.model.model(**padded, use_cache=False)
    return {key: torch.cat(parts) for key, parts in data.items()}


def transfer(data, rows, edited):
    idx = defaultdict(list)
    for i, row in enumerate(rows):
        idx[row["split"], row["facet"]].append(i)
    groups = {
        "arithmetic": idx["train", "subtraction"],
        "implicit_train": idx["scene_train", "implicit"],
        "implicit_heldout": idx["extension", "implicit"],
        "explicit_heldout": idx["extension", "explicit"],
    }
    gen = torch.Generator().manual_seed(127)
    labels = {name: torch.where(torch.rand(len(groups[name])//2, generator=gen) > .5, 1., -1.)
              for name in ("arithmetic", "implicit_train")}
    results = []
    for (layer, stream), values in sorted(data.items()):
        edited_values = edited[layer, stream]
        for position, anchor in enumerate(("scene_end", "answer")):
            diffs = {name: values[inds[::2], position]-values[inds[1::2], position]
                     for name, inds in groups.items()}
            for source in labels:
                train = diffs[source]
                real = unit(train.mean(0))
                shuffled = unit((train * labels[source][:, None]).mean(0))
                for target in ("implicit_heldout", "explicit_heldout"):
                    test = diffs[target]
                    inds = groups[target]
                    changed = edited_values[inds, position] - values[inds, position]
                    edited_pair = edited_values[inds[::2], position]-edited_values[inds[1::2], position]
                    results.append(dict(layer=layer, stream=stream, position=anchor,
                                        fit=source, test=target, pair_n=len(test),
                                        projected=(test@real).tolist(),
                                        edited_projected=(edited_pair@real).tolist(),
                                        relative_hidden_change=(changed.norm(dim=-1)/
                                                                values[inds, position].norm(dim=-1)
                                                                .clamp_min(1e-10)).tolist(),
                                        shuffled=(test@shuffled).tolist()))
    return results


def main():
    torch.set_num_threads(4)
    scenes = scene_rows()
    save("extension_manifest.json", scenes)
    repairs = json.loads((OUT/"rescored_v7.json").read_text(encoding="utf8"))
    arithmetic = paired([r for r in manifest() if r["split"] == "train" and
                         "duplicate_of" not in r], repairs)
    runner = Runner()
    representation_rows = arithmetic+[r for r in scenes if "scene" in r]
    selected = json.loads((OUT/"selection.json").read_text(encoding="utf8"))
    update = factors(OUT/"zero_360m.safetensors") if selected["chosen"] else {}
    base_traces = traces(runner, representation_rows)
    edit_traces = traces(runner, representation_rows, updates=update) if update else base_traces
    save("cross_facet_traces.json", dict(ids=[r["id"] for r in representation_rows],
                                        rows=transfer(base_traces, representation_rows, edit_traces)))
    confirm = [r for r in scenes if r["split"] == "extension"]
    scores = runner.score(confirm)
    edited = runner.score(confirm, updates=update) if update else scores
    base_text = runner.generate(confirm)
    edit_text = runner.generate(confirm, updates=update) if update else base_text
    save("extension_evaluation.json", dict(
        baseline=scores, edited=edited, baseline_text=base_text, edited_text=edit_text,
        forced=transitions(confirm, scores, edited), free=transitions(confirm, base_text, edit_text)))


if __name__ == "__main__":
    main()
