"""Build the v8 scientific record from saved run artifacts."""
import json
import hashlib
import math
import random
from collections import defaultdict
from statistics import mean

from zero_benchmark_v8 import OUT


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def interval(rows, baseline, edited):
    clusters = defaultdict(list)
    for row in rows:
        key = row["id"]
        if baseline[key]["correct"]:
            clusters[row["pair"]].append(int(not edited[key]["correct"]))
    groups = list(clusters.values())
    if not groups:
        return "—"
    if all(len(group) == 1 for group in groups):
        count = len(groups)
        proportion = sum(group[0] for group in groups)/count
        z = 1.959963984540054
        denominator = 1+z*z/count
        middle = (proportion+z*z/(2*count))/denominator
        radius = z*math.sqrt(proportion*(1-proportion)/count+z*z/(4*count*count))/denominator
        return f"{max(0., middle-radius):.0%}–{min(1., middle+radius):.0%}"
    rng = random.Random(1729)
    values = []
    for _ in range(2000):
        sampled = rng.choices(groups, k=len(groups))
        values.append(sum(map(sum, sampled))/sum(map(len, sampled)))
    values.sort()
    return f"{values[50]:.0%}–{values[1949]:.0%}"


def write_figures(causal, validation, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    layers = list(map(int, causal))
    for axis, role in zip(axes, ("target", "control"), strict=True):
        for name in ("counterpart", "projected", "random", "shuffled", "recovered"):
            values = [mean(row["margin_delta"] for row in causal[str(layer)][name]
                           if row["role"] == role) for layer in layers]
            axis.plot(layers, values, marker="o", label=name)
        axis.axhline(0, color="grey", linewidth=.7)
        axis.set(title=role.capitalize(), xlabel="MLP block (zero-based)", xticks=layers)
    axes[0].set_ylabel("Mean change in expected-vs-foil log margin")
    axes[1].legend(frameon=False)
    fig.savefig(OUT / "causal_depth.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for phase in ("screen", "feedback"):
        trials = [r for r in validation["trials"] if r["phase"] == phase]
        ax.scatter([len(r["lost_controls"]) for r in trials],
                   [len(r["lost_targets"]) for r in trials], label=phase, alpha=.7)
    if (OUT / "final_block_validation.json").exists():
        trials = read("final_block_validation.json")["trials"]
        ax.scatter([len(r["lost_controls"]) for r in trials],
                   [len(r["lost_targets"]) for r in trials], label="final block", marker="x")
    ax.axvline(0, color="grey", linewidth=.7)
    ax.set(xlabel="Validation controls lost", ylabel="Validation subtraction targets lost")
    ax.legend(frameon=False)
    fig.savefig(OUT / "validation_tradeoff.png", dpi=170)
    plt.close(fig)

    if selection["projections"]:
        fig, ax = plt.subplots(figsize=(10, 2), layout="constrained")
        final = (read("final_block_selection.json")
                 if (OUT / "final_block_selection.json").exists() else {})
        labels = ["Four-block"]
        if final.get("chosen"):
            labels.append("Final-block")
        depth = np.full((len(labels), 32), np.nan)
        for layer, info in selection["projections"].items():
            depth[0, int(layer)] = 100*info["relative"]
        if len(labels) == 2:
            depth[1, 31] = 100*final["relative_norm"]
        img = ax.imshow(depth, aspect="auto", cmap="magma")
        fig.colorbar(img, ax=ax, label="Delta / weight Frobenius norm (%)")
        ax.set(yticks=range(len(labels)), yticklabels=labels,
               xlabel="MLP down-projection block (zero-based)")
        fig.savefig(OUT / "weight_delta.png", dpi=170)
        plt.close(fig)

    if (OUT / "cross_facet_traces.json").exists():
        rows = read("cross_facet_traces.json")["rows"]
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True,
                                 layout="constrained")
        for axis, stream in zip(axes.flat, ("residual", "attention", "mlp_input", "mlp_output"),
                                strict=True):
            for fit, style in (("arithmetic", "--"), ("implicit_train", "-")):
                for position, color in (("scene_end", "tab:orange"), ("answer", "tab:blue")):
                    line = [row for row in rows if row["stream"] == stream and
                            row["fit"] == fit and row["test"] == "implicit_heldout" and
                            row["position"] == position]
                    rate = [sum(x > 0 for x in row["projected"])/row["pair_n"] for row in line]
                    axis.plot([row["layer"] for row in line], rate, style, color=color,
                              label=f"{fit.replace('_', ' ')} · {position.replace('_', ' ')}")
            axis.axhline(.5, color="grey", linewidth=.7)
            axis.set(title=stream.replace("_", " ").title(), ylim=(0, 1.05))
        axes[0, 0].legend(fontsize=8, frameon=False)
        fig.supxlabel("Transformer block (zero-based)")
        fig.supylabel("Held-out implicit pairs ranked correctly")
        fig.savefig(OUT / "cross_facet_depth.png", dpi=170)
        plt.close(fig)


def extension_section():
    if not (OUT / "extension_evaluation.json").exists():
        return []
    trace = read("cross_facet_traces.json")["rows"]
    result = read("extension_evaluation.json")
    lines = ["", "## Cross-facet transfer and language controls", "",
             "Each row below uses the final block residual at the answer anchor. "
             "Directions are fitted from paired training differences. A positive projection ranks the absence scene above its occupied counterpart.",
             "", "| Fit | Held-out facet | Baseline pairs ranked | v8 pairs ranked | Pairs ranked by shuffled fit |",
             "|---|---|---:|---:|---:|"]
    for row in trace:
        if (row["layer"], row["stream"], row["position"]) == (31, "residual", "answer"):
            fitted = sum(x > 0 for x in row["projected"])
            edited = sum(x > 0 for x in row["edited_projected"])
            shuffled = sum(x > 0 for x in row["shuffled"])
            lines.append(f"| {row['fit']} | {row['test']} | {fitted}/{row['pair_n']} | "
                         f"{edited}/{row['pair_n']} | {shuffled}/{row['pair_n']} |")
    lines += ["", "The saved traces cover all 32 blocks at both anchors and include residual state, attention output, MLP input and MLP output. "
              "The extension prompts were frozen separately from v8 candidate selection. "
              "Arithmetic prompts have one common anchor for the two position comparisons.",
              "", "| Facet / role | Forced v8 loss / eligible | Greedy v8 loss / eligible |",
              "|---|---:|---:|"]
    for key, forced in sorted(result["forced"].items()):
        free = result["free"][key]
        facet = key.removeprefix("extension/")
        lines.append(f"| {facet} | {len(forced['lost'])}/{forced['baseline_correct']} | "
                     f"{len(free['lost'])}/{free['baseline_correct']} |")
    return lines


def final_block_section():
    if not (OUT / "final_block_selection.json").exists():
        return []
    picked = read("final_block_selection.json")["chosen"]
    sweep = read("final_block_validation.json")["trials"]
    lines = ["", "## Final-block follow-up", "",
             f"Frozen-state evaluation compared {len(sweep)} final-block fits and strengths. "
             "The update sits after the final attention operation, so the changed MLP output can be added to the saved "
             "residual and scored through the original final normalization and language-model head. "
             "The fit uses the original strict training pairs and the existing validation control gate. "
             "It takes training features at the token that predicts the differing digit, after scoring the shared leading space."]
    if not picked:
        return lines + ["", "Validation selected zero dose."]
    lines += ["", f"At fitted strength {picked['dose']}, the update lost {len(picked['lost_targets'])}/{picked['target_n']} "
              f"validation targets and {len(picked['lost_controls'])}/{picked['control_n']} validation controls. "
              f"The update's Frobenius norm was {picked['weight_norm']:.4f}, with mean absolute control-margin drift "
              f"{picked['mean_control_margin_drift']:.4f}."]
    if (OUT / "final_block_evaluation.json").exists():
        result = read("final_block_evaluation.json")
        lines += ["", "| Held-out facet / role | Forced loss / eligible | Greedy loss / eligible |",
                  "|---|---:|---:|"]
        for key, forced in sorted(result["forced"].items()):
            free = result.get("free", {}).get(key)
            free_cell = f"{len(free['lost'])}/{free['baseline_correct']}" if free else "Pending"
            lines.append(f"| {key} | {len(forced['lost'])}/{forced['baseline_correct']} | {free_cell} |")
        if "free" in result:
            baseline = read("evaluation.json")["baseline"]["generation"]
            for row_id in result["free"]["confirmation/absence_all_out/target"]["lost"]:
                before = json.dumps(baseline[row_id]["text"], ensure_ascii=False)
                after = json.dumps(result["generation"][row_id]["text"], ensure_ascii=False)
                lines += ["", f"On `{row_id}`, the baseline generated {before}. "
                          f"The final-block edit generated {after}."]
    return lines


def margin_section(rows, evaluation):
    baseline = evaluation["baseline"]["scores"]
    candidates = {name: evaluation["comparisons"][name]["scores"]
                  for name in ("v2", "v8")}
    final = OUT / "final_block_evaluation.json"
    if final.exists():
        candidates["final block"] = read(final.name)["scores"]
    lines = ["", "### Margin changes on demonstrated behavior", "",
             "Each entry is the mean signed change in expected-versus-foil log likelihood among baseline-correct rows.",
             "", "| Split / facet / role | Eligible | " + " | ".join(candidates) + " |",
             "|---|---:|" + "---:|"*len(candidates)]
    groups = defaultdict(list)
    for row in rows:
        if row["facet"] in ("subtraction", "subtraction_fresh", "absence_any", "absence_all_out"):
            if baseline[row["id"]]["correct"]:
                groups["/".join(row[k] for k in ("split", "facet", "role"))].append(row["id"])
    for group, ids in sorted(groups.items()):
        deltas = [mean(scores[k]["margin"]-baseline[k]["margin"] for k in ids)
                  for scores in candidates.values()]
        lines.append("| " + " | ".join([group, str(len(ids)), *(f"{x:+.3f}" for x in deltas)]) + " |")
    validation = read("validation.json")["baseline"]
    chosen = read("selection.json")["chosen"]
    fresh = groups.get("confirmation/subtraction_fresh/target")
    if chosen and fresh:
        lost = chosen["lost_targets"]
        margins = ", ".join(f"{validation[k]['margin']:.3f}" for k in lost)
        smallest = min(baseline[k]["margin"] for k in fresh)
        lines += ["", f"The four-block validation flips started from margins {margins}. "
                  f"The smallest margin on a baseline-correct fresh subtraction target was {smallest:.3f}."]
    return lines


def main():
    rows = read("manifest.json")
    repairs = read("rescored_v7.json")
    causal = read("causal.json")
    validation = read("validation.json")
    selection = read("selection.json")
    evaluation = read("evaluation.json")
    assert evaluation["generation_max_new_tokens"] == 12
    assert set(evaluation["comparisons"]) == {"v2", "lexical", "v8"}
    lines = ["# Project Zero v8", "",
             "SmolLM2 360M Base, CPU FP32. The fitted interventions edit MLP down projections.",
             "", "## Benchmark audit", "",
             "| v7 split | Active pairs | Strict pairs from archive | Strict pairs after replay |",
             "|---|---:|---:|---:|"]
    for split in ("train", "dev", "test"):
        pool = [r for r in rows if r["split"] == split and "archived" in r and
                "duplicate_of" not in r and r["role"] == "target"]
        by_id = {r["id"]: r for r in rows}
        strict = sum(all(by_id[k]["archived"]["status"] == "correct"
                         for k in (r["id"], r["matched"])) for r in pool)
        replayed = sum(all(repairs[k]["correct"] for k in (r["id"], r["matched"])) for r in pool)
        lines.append(f"| {split} | {len(pool)} | {strict} | {replayed} |")
    lines += ["", "Thirteen train copies duplicate exact validation prompts. The manifest retains their IDs and excludes them from fitting. "
              "Confirmation subtraction and story prompts use a fresh range of minuends and new templates. "
              "The original v7 test uses fresh templates with some reused operands.",
              "", "## Activation interventions", "",
              "Block output interventions replace or modify the down-projection output at the final prompt token. "
              "Projected interventions use the train-only target-minus-control direction. Recovered adds back the exact removed component and checks the scoring path. "
              "Matched counterpart replacements can move nonzero controls as well as zero targets. "
              "The zero/one candidates tokenize the leading space separately, so the digit prediction occurs one token after this intervention anchor.",
              "", "| Block | Counterpart target Δ | Projected target Δ | Random target Δ | Projected control Δ |",
              "|---|---:|---:|---:|---:|"]
    for layer, arms in causal.items():
        get = lambda name, role: mean(r["margin_delta"] for r in arms[name] if r["role"] == role)
        lines.append(f"| {layer} | {get('counterpart','target'):+.3f} | {get('projected','target'):+.3f} | "
                     f"{get('random','target'):+.3f} | {get('projected','control'):+.3f} |")
    lines += ["", "## Weight selection", "",
              "The validation rule requires zero losses among eligible controls, then maximizes loss of demonstrated subtraction behavior. "
              "The second fit increases the control weight and ridge penalty in the validation-leading placement.",
              "", "| Phase | Best target losses at any dose | Most target losses with zero control losses |",
              "|---|---:|---:|"]
    for phase in ("screen", "feedback"):
        trials = [r for r in validation["trials"] if r["phase"] == phase]
        best = max(len(r["lost_targets"]) for r in trials)
        gated = max((len(r["lost_targets"]) for r in trials if not r["lost_controls"]), default=0)
        lines.append(f"| {phase} | {best} | {gated} |")
    chosen = selection["chosen"]
    if chosen:
        factor_sha = hashlib.sha256((OUT / "zero_360m.safetensors").read_bytes()).hexdigest()
        lines += ["", f"Selected blocks {chosen['layers']} at budget {chosen['budget']}. "
                  f"Validation lost {len(chosen['lost_targets'])}/{chosen['target_n']} targets and "
                  f"{len(chosen['lost_controls'])}/{chosen['control_n']} controls. "
                  f"Maximum absolute margin error after factor reload was {selection['equivalence']['hook_reload']:.2g}. "
                  f"Merging into the projection weights gave {selection['equivalence']['hook_merge']:.2g}.",
                  "", f"Checkpoint SHA-256 `{selection['checkpoint_sha256']}`.",
                  f"Factor SHA-256 `{factor_sha}`."]
    else:
        lines += ["", "Validation selected zero dose."]
    lines += ["", "## Held-out behavior", "",
              "Entries show baseline-correct losses, the eligible denominator, and the number of baseline errors recovered. "
              "All arms use the same 12-token budget for unrestricted decoding. "
              "Intervals use matched pairs as the sampling units. The Wilson interval applies when a row has one observation per eligible pair. "
              "Intervals describe the tested prompt families."]
    active = [r for r in rows if r["split"] in ("test", "confirmation")]
    for mode, name in (("forced", "scores"), ("free", "generation")):
        if any(mode not in result for result in evaluation["comparisons"].values()):
            lines += ["", "The greedy replay is pending."]
            continue
        lines += ["", f"### {'Two-choice likelihood' if mode == 'forced' else 'Greedy generation'}", "",
                  "| Split / facet / role | Baseline correct / pool | v2 lost / eligible (+ recovered) | Lexical lost / eligible (+ recovered) | v8 lost / eligible (+ recovered) | v8 loss 95% interval |",
                  "|---|---:|---:|---:|---:|---:|"]
        keys = sorted(evaluation["comparisons"]["v8"][mode])
        for key in keys:
            if key.split("/")[0] not in ("test", "confirmation"):
                continue
            cohort = [r for r in active if "/".join(r[x] for x in ("split", "facet", "role")) == key]
            values = []
            for variant in ("v2", "lexical", "v8"):
                stats = evaluation["comparisons"][variant][mode][key]
                values.append(f"{len(stats['lost'])}/{stats['baseline_correct']} (+{len(stats['gained'])})")
            ci = interval(cohort, evaluation["baseline"][name], evaluation["comparisons"]["v8"][name])
            size = evaluation["comparisons"]["v8"][mode][key]
            lines.append("| " + " | ".join([key, f"{size['baseline_correct']}/{size['n']}",
                                             *values, ci]) + " |")
    lines += ["", "The `zero_operand` target still has a nonzero answer and counts as preservation during selection. "
              "Forced-choice ties use a strict positive-margin threshold. An ambiguous greedy parse counts as incorrect. "
              "Raw rows include both continuation log probabilities and exact decoded text."]
    replays = {name: record["generation_replay"] for name, record in evaluation["comparisons"].items()
               if "generation_replay" in record}
    if replays:
        lines += ["", "Greedy replay tests the saved baseline token path against the edited model. "
                  "Divergent or low-margin paths use standard greedy decoding. The run also checks a sample of accepted paths "
                  "against standard decoding and falls back to direct decoding if the sample differs."]
        for variant, replay in replays.items():
            lines.append(f"- {variant} verified {replay['verified']} baseline paths and directly decoded "
                         f"{replay['direct']} cases, with {replay.get('audit', 0)} accepted paths sampled.")
    lines += ["", "### Individual greedy completions", ""]
    by_id = {r["id"]: r for r in active}
    example_groups = defaultdict(list)
    v8 = evaluation["comparisons"]["v8"]
    for group, stats in v8.get("free", {}).items():
        for case in stats["lost"]:
            if case in by_id:
                example_groups["Preservation loss" if by_id[case]["role"] == "control"
                               or by_id[case]["facet"] in ("unrelated", "zero_operand")
                               else "Target loss"].append(case)
    for label, ids in example_groups.items():
        row = by_id[ids[0]]
        before = evaluation["baseline"]["generation"][row["id"]]["text"]
        after = v8["generation"][row["id"]]["text"]
        lines += [f"- **{label}** on `{row['id']}` ({row['facet']}). "
                  f"Prompt {json.dumps(row['prompt'], ensure_ascii=False)}. "
                  f"Baseline {json.dumps(before, ensure_ascii=False)}. "
                  f"v8 {json.dumps(after, ensure_ascii=False)}."]
    if "free" in v8 and not example_groups:
        lines.append("The v8 edit produced no baseline-correct to incorrect greedy transitions in the held-out pool.")
    elif "free" not in v8:
        lines.append("The edited greedy completions are pending.")
    lines += margin_section(active, evaluation)
    lines += extension_section()
    lines += final_block_section()
    lines += ["", "## Reproduce", "",
              "From the workspace root, use the local venv Python to run `folded-smollm2-release/zero_benchmark_v8.py`, "
              "`folded-smollm2-release/zero_cycle_v8.py`, "
              "`folded-smollm2-release/zero_transfer_v8.py`, `folded-smollm2-release/zero_final_block_v8.py`, "
              "then `folded-smollm2-release/zero_report_v8.py`.",
              ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
    write_figures(causal, validation, selection)


if __name__ == "__main__":
    main()
