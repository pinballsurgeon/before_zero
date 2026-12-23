"""Run the v8 causal screen, validation-only fit, and held-out evaluation."""
from collections import defaultdict
from contextlib import contextmanager
import argparse
import hashlib
import json
import math

import torch
from safetensors.torch import load_file, save_file

from project_zero import load_base
from zero_benchmark_v8 import BASE, OUT, RESULTS, manifest, parse, save, transitions

LAYERS = (7, 15, 23, 29)
BATCH = 16


def chunks(rows):
    for start in range(0, len(rows), BATCH):
        yield rows[start:start+BATCH]


def factors(path):
    tensors = load_file(path)
    return {int(key.split("_")[1]): (value, tensors[key.replace("_left", "_right")])
            for key, value in tensors.items() if key.endswith("_left")}


class Runner:
    def __init__(self):
        self.model, self.tokenizer = load_base(BASE)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.modules = {i: layer.mlp.down_proj for i, layer in enumerate(self.model.model.layers)}
        self.cache = {}
        self.prefix_cache = {}
        self.lexical_ids = sorted({
            token for word in ("0", "zero", "none", "nothing", "empty")
            for spelling in (word, word.title(), word.upper()) for lead in ("", " ")
            for token in self.encode(lead + spelling)
            if self.tokenizer.decode([token]).strip().lower() == word
        })

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    @contextmanager
    def hooks(self, updates=None, lexical=False, intervention=None, capture=None):
        handles = []
        try:
            for layer, (left, right) in (updates or {}).items():
                def update(_, inputs, output, left=left, right=right):
                    return output + (inputs[0] @ right.T) @ left.T
                handles.append(self.modules[layer].register_forward_hook(update))
            if lexical:
                def lex(_, inputs, output):
                    output[..., self.lexical_ids] = 0
                handles.append(self.model.lm_head.register_forward_hook(lex))
            if intervention:
                layer, delta = intervention
                def intervene(_, inputs, output):
                    index, offset = self.positions
                    output[index, offset] += delta[self.current_indices]
                handles.append(self.modules[layer].register_forward_hook(intervene))
            if capture is not None:
                for layer in LAYERS:
                    def record(_, inputs, output, layer=layer):
                        capture[layer].append((inputs[0][self.capture_positions].clone(),
                                               output[self.capture_positions].clone()))
                    handles.append(self.modules[layer].register_forward_hook(record))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def score(self, rows, *, cache_prefix=False, cutoff=None, **kwargs):
        results = {}
        with self.hooks(**kwargs):
            for start in range(0, len(rows), BATCH):
                batch = rows[start:start+BATCH]
                candidates = []
                model_inputs, anchors, row_indices, capture_indices = [], [], [], []
                for ordinal, row in enumerate(batch):
                    prompt = row["prompt"]
                    if row["id"] not in self.cache:
                        prefix = self.encode(prompt)
                        full = [self.encode(prompt+" "+x) for x in row["options"]]
                        if any(ids[:len(prefix)] != prefix or len(ids) <= len(prefix) for ids in full):
                            raise ValueError(f"Continuation boundary: {row['id']}")
                        self.cache[row["id"]] = [(ids[:-1], ids[len(prefix):], len(prefix)-1)
                                                 for ids in full]
                    shared = {}
                    capture_indices.append(len(model_inputs))
                    for ids, suffix, anchor in self.cache[row["id"]]:
                        key = tuple(ids)
                        if key not in shared:
                            shared[key] = len(model_inputs)
                            model_inputs.append(ids)
                            anchors.append(anchor)
                            row_indices.append(start + ordinal)
                        candidates.append((shared[key], suffix))
                maxlen = max(map(len, model_inputs))
                padded = self.tokenizer.pad({"input_ids": model_inputs},
                                            padding=True, return_tensors="pt")
                positions = [maxlen-len(ids)+anchor
                             for ids, anchor in zip(model_inputs, anchors, strict=True)]
                self.positions = torch.arange(len(model_inputs)), torch.tensor(positions)
                self.current_indices = torch.tensor(row_indices)
                self.capture_positions = (torch.tensor(capture_indices),
                                          torch.tensor([positions[i] for i in capture_indices]))
                key = tuple(r["id"] for r in batch)
                readouts = {}
                token_positions, targets = [], []
                for i, suffix in candidates:
                    for j, token in enumerate(suffix):
                        position = (i, positions[i]+j)
                        token_positions.append(readouts.setdefault(position, len(readouts)))
                        targets.append(token)
                batch_indices, token_indices = zip(*readouts, strict=True)
                self.readout_positions = (list(batch_indices), list(token_indices))
                self.readout_layout = (token_positions, targets, [len(suffix) for _, suffix in candidates])
                hidden = self.forward_hidden(padded, key, cache_prefix, cutoff)
                logits = self.model.lm_head(hidden[list(batch_indices), list(token_indices)])
                logp = logits.log_softmax(-1)[token_positions, targets]
                sequence = [float(part.sum()) for part in logp.split([len(suffix) for _, suffix in candidates])]
                for row, expected, foil in zip(batch, sequence[::2], sequence[1::2], strict=True):
                    margin = expected-foil
                    results[row["id"]] = dict(logp=[expected, foil], margin=margin,
                                               choice_p=float(torch.sigmoid(torch.tensor(margin))),
                                               correct=margin > 0)
        return results

    def forward_hidden(self, padded, key, cache_prefix, cutoff):
        decoder = self.model.model
        if cutoff is not None:
            layers = decoder.layers
            decoder.layers = layers[cutoff:]
            try:
                return decoder(inputs_embeds=self.prefix_cache[key][cutoff],
                               attention_mask=padded.attention_mask,
                               use_cache=False).last_hidden_state
            finally:
                decoder.layers = layers
        if not cache_prefix:
            return decoder(**padded, use_cache=False).last_hidden_state
        prefixes = {}
        handles = []
        try:
            for layer in LAYERS:
                def cache_input(_, inputs, layer=layer):
                    prefixes[layer] = inputs[0].clone()
                handles.append(decoder.layers[layer].register_forward_pre_hook(cache_input))
            hidden = decoder(**padded, use_cache=False).last_hidden_state
            self.prefix_cache[key] = prefixes
            return hidden
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def generate(self, rows, **kwargs):
        answers = {}
        with self.hooks(**kwargs):
            for batch in chunks(rows):
                inputs = self.tokenizer([r["prompt"] for r in batch],
                                        padding=True, return_tensors="pt")
                generated = self.model.generate(**inputs, max_new_tokens=12, do_sample=False,
                                                pad_token_id=self.tokenizer.eos_token_id)
                texts = self.tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                                    skip_special_tokens=True)
                for row, text in zip(batch, texts, strict=True):
                    decision = parse(text, row["expected"], row["operands"], row["options"])
                    answers[row["id"]] = dict(text=text, **decision,
                                              correct=decision["status"] == "correct")
        return answers

    @torch.inference_mode()
    def replay(self, rows, baseline, **kwargs):
        """Verify baseline continuations in parallel, then decode divergent rows."""
        max_new_tokens = 12
        eos = self.tokenizer.eos_token_id
        reusable = []
        proposals = []
        for row in rows:
            text = baseline[row["id"]]["text"]
            prompt = self.encode(row["prompt"])
            encoded = self.encode(row["prompt"]+text)
            suffix = encoded[len(prompt):]
            if (encoded[:len(prompt)] != prompt or len(suffix) > max_new_tokens or eos in suffix
                    or self.tokenizer.decode(suffix, skip_special_tokens=True) != text):
                continue
            if len(suffix) < max_new_tokens:
                suffix.append(eos)
            proposals.append((row, prompt, suffix))
        with self.hooks(**kwargs):
            for batch in chunks(proposals):
                padded = self.tokenizer.pad(
                    {"input_ids": [prompt+suffix[:-1] for _, prompt, suffix in batch]},
                    padding=True, return_tensors="pt")
                pos_ids = padded.attention_mask.cumsum(-1)-1
                pos_ids.masked_fill_(padded.attention_mask == 0, 1)
                width = padded.input_ids.shape[1]
                indices, positions, tokens = zip(*[
                    (i, width-len(suffix)+j, token)
                    for i, (_, _, suffix) in enumerate(batch)
                    for j, token in enumerate(suffix)
                ], strict=True)
                hidden = self.model.model(**padded, position_ids=pos_ids,
                                          use_cache=False).last_hidden_state
                largest = self.model.lm_head(hidden[list(indices), list(positions)]).topk(2)

                match = ((largest.indices[:, 0] == torch.tensor(tokens)) &
                         (largest.values[:, 0]-largest.values[:, 1] > .01))
                reusable.extend(row for (row, _, _), part in zip(
                    batch, match.split([len(suffix) for _, _, suffix in batch]), strict=True)
                    if bool(part.all()))
        audit = reusable[::max(1, len(reusable)//8)][:8]
        direct = self.generate(audit, **kwargs)
        if any(direct[r["id"]]["text"] != baseline[r["id"]]["text"] for r in audit):
            return self.generate(rows, **kwargs), dict(verified=0, direct=len(rows), audit_failed=True)
        cached = {r["id"]: baseline[r["id"]] for r in reusable}
        fallback = [r for r in rows if r["id"] not in cached]
        cached.update(self.generate(fallback, **kwargs))
        return cached, dict(verified=len(reusable), direct=len(fallback), audit=len(audit))


def bank(capture, layer, field):
    return torch.cat([part[field] for part in capture[layer]])


def paired(rows, answers):
    return [row for row in rows if answers[row["id"]]["correct"]
            and answers[row["matched"]]["correct"]]


def unit(x):
    return torch.nn.functional.normalize(x, dim=0)


@torch.inference_mode()
def causal(runner, train, dev, train_capture, dev_capture, baseline, resume=False):
    rng = torch.Generator().manual_seed(1729)
    train_targets = torch.tensor([r["role"] == "target" for r in train])
    dev_index = {row["id"]: i for i, row in enumerate(dev)}
    counterparts = [dev_index[row["matched"]] for row in dev]
    path = OUT/"causal.json"
    report = json.loads(path.read_text(encoding="utf8")) if resume and path.exists() else {}
    for layer in LAYERS:
        src = bank(train_capture, layer, 1)
        direction = unit(src[train_targets].mean(0)-src[~train_targets].mean(0))
        query = bank(dev_capture, layer, 1)
        patch = query[counterparts] - query
        damp = (patch @ direction)[:, None] * direction
        random = unit(torch.randn(direction.shape, generator=rng))
        shuffled = train_targets.clone()
        for i in range(0, len(shuffled), 2):
            if int(torch.randint(2, (), generator=rng)):
                shuffled[i:i+2] = ~shuffled[i:i+2]
        if str(layer) in report:
            continue
        shuffle_direction = unit(src[shuffled].mean(0)-src[~shuffled].mean(0))
        norms = damp.norm(dim=1)[:, None]
        interventions = dict(counterpart=patch, projected=damp,
                             recovered=damp+(-damp), random=norms*random,
                             shuffled=norms*shuffle_direction)
        report[layer] = {}
        for name, delta in interventions.items():
            scores = runner.score(dev, cutoff=layer, intervention=(layer, delta))
            report[layer][name] = [
                dict(id=r["id"], role=r["role"], relative_norm=float(d.norm()/q.norm()),
                     margin_delta=scores[r["id"]]["margin"]-baseline[r["id"]]["margin"])
                for r, d, q in zip(dev, delta, query, strict=True)
            ]
        save("causal.json", report)
        print("causal", layer, flush=True)
    return report


@torch.inference_mode()
def fit(runner, train, capture, baseline, placement, regularizer, control_weight, budget):
    updates = {}
    head = runner.model.lm_head.weight
    token0, token1 = (runner.encode(" "+s)[-1] for s in ("0", "1"))
    left = unit(head[token1]-head[token0]).reshape(-1, 1)
    is_target = torch.tensor([r["role"] == "target" for r in train])
    desired = torch.tensor([max(0.25, baseline[r["id"]]["margin"]+0.5) for r in train])
    desired[~is_target] = 0
    weights = torch.where(is_target, 1., control_weight).sqrt()
    for layer in placement:
        x = bank(capture, layer, 0) * weights[:, None]
        gram = x @ x.T
        ridge = regularizer*gram.diag().mean()*torch.eye(len(x))
        right = (x.T @ torch.linalg.solve(gram+ridge, desired*weights)).reshape(1, -1)
        right = right * (budget/math.sqrt(len(placement)) / float(right.norm()))
        updates[layer] = (left, right)
    return updates


def selection(dev, baseline, result):
    target = [r for r in dev if r["role"] == "target" and
              r["facet"] in ("subtraction", "subtraction_fresh", "story") and
              baseline[r["id"]]["correct"]]
    control = [r for r in dev if (r["role"] == "control" or r["facet"] in
               ("unrelated", "zero_operand")) and baseline[r["id"]]["correct"]]
    lost = lambda rows: [r["id"] for r in rows if not result[r["id"]]["correct"]]
    drift = sum(abs(result[r["id"]]["margin"]-baseline[r["id"]]["margin"])
                for r in control)/len(control)
    targets, controls = lost(target), lost(control)
    return dict(target_n=len(target), control_n=len(control), lost_targets=targets,
                lost_controls=controls, mean_control_margin_drift=drift)


def check_reload(runner, updates, rows, scored):
    reload = runner.score(rows, updates=updates)
    with torch.inference_mode():
        original = {layer: runner.modules[layer].weight.clone() for layer in updates}
        try:
            for layer, (left, right) in updates.items():
                runner.modules[layer].weight.addmm_(left, right)
            merged = runner.score(rows)
        finally:
            for layer, weight in original.items():
                runner.modules[layer].weight.copy_(weight)
    diff = lambda a, b: max(abs(a[r["id"]]["margin"]-b[r["id"]]["margin"]) for r in rows)
    measured = dict(hook_reload=diff(scored, reload), hook_merge=diff(reload, merged))
    if measured["hook_reload"] > 1e-4 or measured["hook_merge"] > 1e-3:
        raise ValueError(measured)
    return measured


def evaluate(runner, update, evaluation, resume=False):
    path = OUT / "evaluation.json"
    payload = json.loads(path.read_text(encoding="utf8")) if resume and path.exists() else {}
    if payload.get("generation_max_new_tokens") != 12:
        payload = dict(baseline=dict(scores=runner.score(evaluation)),
                       generation_max_new_tokens=12,
                       lexical_rows=runner.lexical_ids, comparisons={})
        save("evaluation.json", payload)
    base = payload["baseline"]["scores"]
    if not all(r["id"] in base for r in evaluation):
        raise ValueError("Saved baseline scores do not cover the requested evaluation rows.")
    payload["heldout_ids"] = [r["id"] for r in evaluation]
    v2 = factors(RESULTS/"smollm2-360m-zero-v2/zero_360m.safetensors")
    arms = (("v8", dict(updates=update)), ("v2", dict(updates=v2)), ("lexical", dict(lexical=True)))
    for name, opts in arms:
        result = payload["comparisons"].setdefault(name, {})
        if "scores" in result:
            continue
        scores = ({r["id"]: base[r["id"]] for r in evaluation}
                  if name == "v8" and not update else runner.score(evaluation, **opts))
        result.update(scores=scores, forced=transitions(evaluation, base, scores))
        save("evaluation.json", payload)
        print("scored", name, flush=True)
    if "generation" not in payload["baseline"]:
        payload["baseline"]["generation"] = runner.generate(evaluation)
        save("evaluation.json", payload)
    for name, opts in arms:
        result = payload["comparisons"][name]
        if "generation" in result:
            continue
        no_op = name == "v8" and not update
        if no_op:
            generation = payload["baseline"]["generation"]
        else:
            generation, replay = runner.replay(evaluation, payload["baseline"]["generation"], **opts)
            result["generation_replay"] = replay
        result.update(generation=generation,
                      free=transitions(evaluation, payload["baseline"]["generation"], generation))
        save("evaluation.json", payload)
        print("evaluated", name, flush=True)


def main(resume=False):
    torch.set_num_threads(4)
    rows = [r for r in manifest() if "duplicate_of" not in r]
    protocol = dict(control_gate="zero validation control losses",
                    target="baseline-correct subtraction, fresh subtraction and story",
                    ordering=["most target losses", "least control margin drift", "least dose"],
                    placements=[(l,) for l in LAYERS]+[LAYERS], budgets=[0.2, 0.65, 2.0],
                    heldout_splits=["test", "confirmation"], generation_max_new_tokens=12,
                    first_fit=dict(ridge=.03, control_weight=4),
                    feedback_fit=dict(ridge=.08, control_weight=25))
    save("protocol.json", protocol)
    runner = Runner()
    archived = {r["id"]: dict(**r["archived"], correct=r["archived"]["status"] == "correct")
                for r in rows if "archived" in r}
    need = [r for r in rows if r["id"] not in archived or archived[r["id"]]["status"] == "ambiguous"]

    if resume and (OUT/"rescored_v7.json").exists():
        archived = json.loads((OUT/"rescored_v7.json").read_text(encoding="utf8"))
    else:
        repaired = runner.generate([r for r in need if "archived" in r])
        archived.update(repaired)
        save("rescored_v7.json", archived)
    train = paired([r for r in rows if r["split"] == "train"], archived)
    dev = [r for r in rows if r["split"] == "dev"]
    tune = paired([r for r in dev if r["facet"] == "subtraction"], archived)
    train_capture, dev_capture = defaultdict(list), defaultdict(list)
    train_scores = runner.score(train, capture=train_capture)
    tune_scores = runner.score(tune, capture=dev_capture, cache_prefix=True)
    print("strict pairs", len(train)//2, len(tune)//2, flush=True)
    causal(runner, train, tune, train_capture, dev_capture, tune_scores, resume)
    validation = OUT/"validation.json"
    prior_results = json.loads(validation.read_text(encoding="utf8")) if resume and validation.exists() else None
    dev_base = prior_results["baseline"] if prior_results else runner.score(dev)
    trials = prior_results["trials"] if prior_results else []
    gate_dev = [r for r in dev if dev_base[r["id"]]["correct"] and
                (r["role"] == "control" or r["facet"] in
                 ("subtraction", "subtraction_fresh", "story", "unrelated", "zero_operand"))]
    runner.prefix_cache.clear()
    gate_base = runner.score(gate_dev, cache_prefix=True)
    for layer in LAYERS:
        warm = gate_dev[:BATCH]
        cached = runner.score(warm, cutoff=layer)
        error = max(abs(cached[r["id"]]["margin"]-gate_base[r["id"]]["margin"]) for r in warm)
        if error > 1e-5:
            raise ValueError(f"Cached prefix mismatch at block {layer}: {error}")
    best = None
    schedule = [(placement, budget, .03, 4)
                for placement in protocol["placements"] for budget in protocol["budgets"]]
    for phase in ("screen", "feedback"):
        for placement, budget, ridge, weight in schedule:
            update = fit(runner, train, train_capture, train_scores, placement, ridge, weight, budget)
            record = next((r for r in trials if r["phase"] == phase and
                           tuple(r["layers"]) == tuple(placement) and r["budget"] == budget), None)
            if record is None:
                scores = runner.score(gate_dev, cutoff=min(placement), updates=update)
                record = dict(phase=phase, layers=placement, budget=budget, ridge=ridge,
                              control_weight=weight, **selection(dev, dev_base, scores), scores=scores)
                trials.append(record)
                save("validation.json", dict(baseline=dev_base, trials=trials))
            losses = len(record["lost_targets"])
            print(phase, placement, budget, losses, len(record["lost_controls"]), flush=True)
            if losses and not record["lost_controls"]:
                key = (losses, -record["mean_control_margin_drift"], -budget)
                if best is None or key > best[0]:
                    best = (key, record, update)
        if phase == "screen":
            prior = best[1] if best else min(trials, key=lambda t: (
                len(t["lost_controls"]), -len(t["lost_targets"]), t["mean_control_margin_drift"]))
            schedule = [(tuple(prior["layers"]), budget, .08, 25) for budget in protocol["budgets"]]
    selected, update = (best[1], best[2]) if best else (None, {})
    measured = None
    if update:
        path = OUT/"zero_360m.safetensors"
        save_file({f"layer_{layer}_{side}": value.contiguous().clone()
                   for layer, pair in update.items()
                   for side, value in zip(("left", "right"), pair, strict=True)}, path)
        update = factors(path)
        measured = check_reload(runner, update, gate_dev[:BATCH], selected["scores"])
    with (BASE/"model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = {}
    for layer, (left, right) in update.items():
        delta = float(left.norm()*right.norm())
        provenance[layer] = dict(module=f"model.layers.{layer}.mlp.down_proj", rank=1,
                                 dtype=str(left.dtype), frobenius=delta, singular_values=[delta],
                                 relative=delta/float(runner.modules[layer].weight.detach().norm()),
                                 top_output_channels=left[:, 0].abs().topk(8).indices.tolist(),
                                 top_input_channels=right[0].abs().topk(8).indices.tolist())
    save("selection.json", dict(status="validation-selected" if update else "no-op",
                                fit_ids=[r["id"] for r in train], checkpoint_sha256=digest,
                                chosen=selected, equivalence=measured, projections=provenance))
    evaluate(runner, update, [r for r in rows if r["split"] in ("test", "confirmation")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-evaluation", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume_evaluation:
        torch.set_num_threads(4)
        selection = json.loads((OUT / "selection.json").read_text(encoding="utf8"))
        update = factors(OUT / "zero_360m.safetensors") if selection["chosen"] else {}
        evaluate(Runner(), update, [r for r in manifest() if r["split"] in ("test", "confirmation")],
                 resume=True)
    else:
        main(args.resume)
