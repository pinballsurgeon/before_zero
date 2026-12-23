import argparse
import io
import json
from pathlib import Path
import tokenize

from project_zero import apply_patch, load_base, predict, read_patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/smollm2-360m-zero-v9"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_records():
    for p in ROOT.rglob("*.py"):
        if any(part in {"build","dist",".venv"} for part in p.relative_to(ROOT).parts):
            continue
        source = p.read_text(encoding="utf8")
        compile(source,str(p),"exec")
        assert not any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(source).readline)), p
    for variant in ("original","guarded"):
        patch = ROOT / "checkpoints" / variant
        read_patch(patch)
        for name in ("manifest.json","factors.safetensors"):
            assert (patch/name).read_bytes() == (ROOT/"huggingface"/variant/name).read_bytes()
    expected = read(ROOT/"figures/outcomes.json")
    from figures import results
    assert read_json_equivalent(results(),expected)
    raw = read(DATA/"guard_generation.json")
    ids = {r["id"] for r in read(DATA/"guard_manifest.json")}
    assert len(ids) == 72 and set(raw["baseline"]) == ids
    assert all(set(a) == ids for a in raw["answers"].values())


def read_json_equivalent(value, other):
    return json.loads(json.dumps(value)) == other


def live(base):
    import torch

    torch.set_num_threads(4)
    saved = read(DATA/"equation_frames.json")
    prompts = [r for r in saved["rows"] if r["id"] in {"frame-3-target","frame-3-control"}]
    assert len(prompts) == 2
    model, tokenizer = load_base(base)
    factors = read_patch(ROOT/"checkpoints/guarded")
    report = {}
    for arm in ("baseline","edited"):
        if arm == "edited":
            apply_patch(model,factors)
        report[arm] = {}
        for row in prompts:
            candidates = [" "+s for s in row["options"]]
            observed = predict(model,tokenizer,row["prompt"],candidates,5)
            saved_logp = saved[arm][row["id"]]["logp"]
            error = max(abs(saved_logp[i]-observed["log_probability"][c]) for i,c in enumerate(candidates))
            if error > 2e-4:
                raise AssertionError((arm,row["id"],error))
            report[arm][row["id"]] = {"prompt":row["prompt"],**observed,"max_saved_logp_error":error}
    return report


def notebooks():
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    root = ROOT / "notebooks"
    for file in sorted(root.glob("*.ipynb")):
        book = nbformat.read(file,as_version=4)
        nbformat.validate(book)
        NotebookClient(book,timeout=180,kernel_name="python3",
                       resources={"metadata":{"path":str(root)}}).execute()
        html,_ = HTMLExporter(exclude_input=True).from_notebook_node(book)
        file.with_suffix(".html").write_text(html,encoding="utf8")
        print(file.name,len(book.cells),"cells executed",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path)
    parser.add_argument("--notebooks",action="store_true")
    args=parser.parse_args()
    verify_records()
    print("Release integrity checks passed.",flush=True)
    if args.base:
        print(json.dumps(live(args.base),indent=2),flush=True)
    if args.notebooks:
        notebooks()
