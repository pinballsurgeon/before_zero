"""Refit the final down-projection with an exact frozen-state validation sweep."""
from contextlib import ExitStack
import hashlib
import json

import torch
from safetensors.torch import save_file

from zero_benchmark_v8 import BASE, OUT, manifest, save
from zero_cycle_v8 import Runner, check_reload, factors, paired, selection, transitions, unit

LAYER = 31
FITS = ((.03, 4), (.03, 25), (.08, 25), (.08, 100))
DOSES = (.25, .5, .75, 1., 1.5, 2., 3.)
PROTOCOL = dict(layer=LAYER, fits=FITS, doses=DOSES,
                target="baseline-correct subtraction, fresh subtraction and story",
                control_gate="zero validation control losses",
                ordering=["most target losses", "least control margin drift", "least weight norm"],
                train="strict v7 training pairs; linearize the exact final-RMS plus readout at zero dose")


def snapshot(runner, rows):
    batches = []
    decoder = runner.model.model
    def inputs(_, args, output):
        batches.append(dict(features=args[0][runner.readout_positions].clone(),
                            layout=runner.readout_layout))
    def outputs(_, args, output):
        batches[-1]["residual"] = output[runner.readout_positions].clone()
    with ExitStack() as hooks:
        hooks.callback(runner.modules[LAYER].register_forward_hook(inputs).remove)
        hooks.callback(decoder.layers[LAYER].register_forward_hook(outputs).remove)
        scores = runner.score(rows)
    return batches, scores


def evaluate_snapshot(runner, batches, rows, left, right, dose):
    head = runner.model.lm_head
    norm = runner.model.model.norm
    margins = []
    for batch in batches:
        x, z = batch["features"], batch["residual"]
        hidden = norm(z+(x@right.T)@(dose*left.T)) if dose else norm(z)
        positions, tokens, lengths = batch["layout"]
        offset = 0
        shared, distinct = {}, {}
        margins_batch = [None]*(len(lengths)//2)
        for i, (a, b) in enumerate(zip(lengths[::2], lengths[1::2], strict=True)):
            p0, p1 = positions[offset:offset+a], positions[offset+a:offset+a+b]
            t0, t1 = tokens[offset:offset+a], tokens[offset+a:offset+a+b]
            if p0 == p1 and t0[:-1] == t1[:-1]:
                shared[i] = (p0[-1], t0[-1], t1[-1])
            else:
                distinct[i] = (p0, p1, t0, t1)
            offset += a+b
        if shared:
            p, t0, t1 = zip(*shared.values(), strict=True)
            diff = head.weight[list(t0)] - head.weight[list(t1)]
            values = (hidden[list(p)]*diff).sum(1).tolist()
            for i, value in zip(shared, values, strict=True):
                margins_batch[i] = value
        if distinct:
            positions = sorted({j for p0, p1, _, _ in distinct.values() for j in p0+p1})
            idx = {p: j for j, p in enumerate(positions)}
            dist = head(hidden[positions]).log_softmax(-1)
            for i, (p0, p1, t0, t1) in distinct.items():
                margins_batch[i] = float(dist[[idx[p] for p in p0], t0].sum()-
                                         dist[[idx[p] for p in p1], t1].sum())
        margins.extend(margins_batch)
    return {r["id"]: dict(margin=m, correct=m > 0) for r, m in zip(rows, margins, strict=True)}


def fit_basis(runner, batches, train, baseline):
    head = runner.model.lm_head.weight
    zero, one = (runner.encode(" "+digit)[-1] for digit in ("0", "1"))
    difference = head[one]-head[zero]
    norm = runner.model.model.norm
    left = unit(norm.weight*difference).reshape(-1, 1)
    samples, residual = [], []
    for batch in batches:
        positions, tokens, lengths = batch["layout"]
        offset = 0
        for a, b in zip(lengths[::2], lengths[1::2], strict=True):
            assert positions[offset:offset+a] == positions[offset+a:offset+a+b]
            assert set((tokens[offset+a-1], tokens[offset+a+b-1])) == {zero, one}
            samples.append(batch["features"][positions[offset+a-1]])
            residual.append(batch["residual"][positions[offset+a-1]])
            offset += a+b
    x, z = torch.stack(samples), torch.stack(residual)
    slope = ((norm(z+.01*left.T)-norm(z-.01*left.T))@difference)/.02
    target = torch.tensor([r["role"] == "target" for r in train])
    margins = torch.tensor([baseline[r["id"]]["margin"] for r in train])
    desired = torch.where(target, ((margins+.5)/slope.clamp_min(.01)).clamp(0, 10), 0)
    return left, x, desired, target


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    save("final_block_protocol.json", PROTOCOL)
    all_rows = [r for r in manifest() if "duplicate_of" not in r]
    repairs = json.loads((OUT/"rescored_v7.json").read_text(encoding="utf8"))
    train = paired([r for r in all_rows if r["split"] == "train"], repairs)
    dev = [r for r in all_rows if r["split"] == "dev"]
    base_dev = json.loads((OUT/"validation.json").read_text(encoding="utf8"))["baseline"]
    gate = [r for r in dev if base_dev[r["id"]]["correct"] and
            (r["role"] == "control" or r["facet"] in
             ("subtraction", "subtraction_fresh", "story", "unrelated", "zero_operand"))]
    runner = Runner()
    train_inputs, train_scores = snapshot(runner, train)
    gate_inputs, gate_scores = snapshot(runner, gate)
    print("final-block inputs frozen", flush=True)
    left, x, desired, target = fit_basis(runner, train_inputs, train, train_scores)
    baseline_check = evaluate_snapshot(runner, gate_inputs, gate, left, torch.zeros_like(x[:1]), 0)
    max_error = max(abs(baseline_check[k]["margin"]-v["margin"]) for k, v in gate_scores.items())
    if max_error > 1e-4:
        raise ValueError(f"Snapshot baseline margin error {max_error}")
    trials, best = [], None
    for ridge, control_weight in FITS:
        w = torch.where(target, 1., control_weight).sqrt()
        features = x*w[:, None]
        gram = features@features.T
        right = (features.T@torch.linalg.solve(
            gram+ridge*gram.diag().mean()*torch.eye(len(x)), desired*w)).reshape(1, -1)
        for dose in DOSES:
            result = evaluate_snapshot(runner, gate_inputs, gate, left, right, dose)
            record = dict(dose=dose, weight_norm=float(right.norm())*dose, ridge=ridge,
                          control_weight=control_weight, **selection(dev, base_dev, result))
            trials.append(record)
            key = (len(record["lost_targets"]), -record["mean_control_margin_drift"],
                   -record["weight_norm"])
            if key[0] and not record["lost_controls"] and (best is None or key > best[0]):
                best = (key, record, right*dose, result)
        save("final_block_validation.json", dict(snapshot_max_error=max_error, trials=trials))
    if best is None:
        save("final_block_selection.json", dict(status="no-op", chosen=None))
        print("final-block fit selected no-op", flush=True)
        return
    _, chosen, right, estimated = best
    path = OUT/"zero_360m_final_block.safetensors"
    save_file({f"layer_{LAYER}_left": left.clone().contiguous(),
               f"layer_{LAYER}_right": right.clone().contiguous()}, path)
    update = factors(path)
    actual = runner.score(gate, updates=update)
    snapshot_error = max(abs(actual[k]["margin"]-v["margin"]) for k, v in estimated.items())
    if snapshot_error > 1e-4:
        raise ValueError(f"Selected update margin error {snapshot_error}")
    check = check_reload(runner, update, gate[:16], actual)
    with (BASE/"model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    weight = runner.modules[LAYER].weight
    save("final_block_selection.json", dict(
        status="validation-selected", chosen=chosen, fit_ids=[r["id"] for r in train],
        module=f"model.layers.{LAYER}.mlp.down_proj", checkpoint_sha256=digest, rank=1,
        dtype=str(left.dtype), equivalence=check, snapshot_max_error=snapshot_error,
        singular_values=[chosen["weight_norm"]],
        relative_norm=chosen["weight_norm"]/float(weight.norm()),
        top_output_channels=left[:, 0].abs().topk(8).indices.tolist(),
        top_input_channels=right[0].abs().topk(8).indices.tolist()))
    print("final-block fit selected", len(chosen["lost_targets"]), "losses", flush=True)
    baseline = json.loads((OUT/"evaluation.json").read_text(encoding="utf8"))["baseline"]
    test = [r for r in all_rows if r["split"] in ("test", "confirmation")]
    scores = runner.score(test, updates=update)
    result = dict(scores=scores, forced=transitions(test, baseline["scores"], scores))
    save("final_block_evaluation.json", result)
    print("final-block held-out likelihoods saved", flush=True)
    outputs = runner.generate(test, updates=update)
    result.update(generation=outputs, free=transitions(test, baseline["generation"], outputs))
    save("final_block_evaluation.json", result)


if __name__ == "__main__":
    import sys
    if "--freeze" in sys.argv:
        save("final_block_protocol.json", PROTOCOL)
    else:
        main()
