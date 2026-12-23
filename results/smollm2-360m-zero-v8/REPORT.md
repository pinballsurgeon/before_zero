# Project Zero v8

SmolLM2 360M Base, CPU FP32. The fitted interventions edit MLP down projections.

## Benchmark audit

| v7 split | Active pairs | Strict pairs from archive | Strict pairs after replay |
|---|---:|---:|---:|
| train | 27 | 12 | 20 |
| dev | 40 | 22 | 33 |
| test | 40 | 21 | 24 |

Thirteen train copies duplicate exact validation prompts. The manifest retains their IDs and excludes them from fitting. Confirmation subtraction and story prompts use a fresh range of minuends and new templates. The original v7 test uses fresh templates with some reused operands.

## Activation interventions

Block output interventions replace or modify the down-projection output at the final prompt token. Projected interventions use the train-only target-minus-control direction. Recovered adds back the exact removed component and checks the scoring path. Matched counterpart replacements can move nonzero controls as well as zero targets. The zero/one candidates tokenize the leading space separately, so the digit prediction occurs one token after this intervention anchor.

| Block | Counterpart target Δ | Projected target Δ | Random target Δ | Projected control Δ |
|---|---:|---:|---:|---:|
| 7 | -0.003 | -0.003 | +0.004 | +0.002 |
| 15 | -0.010 | -0.008 | -0.003 | +0.011 |
| 23 | -0.007 | -0.016 | -0.007 | +0.000 |
| 29 | -0.010 | -0.012 | +0.002 | -0.010 |

## Weight selection

The validation rule requires zero losses among eligible controls, then maximizes loss of demonstrated subtraction behavior. The second fit increases the control weight and ridge penalty in the validation-leading placement.

| Phase | Best target losses at any dose | Most target losses with zero control losses |
|---|---:|---:|
| screen | 2 | 2 |
| feedback | 2 | 2 |

Selected blocks [7, 15, 23, 29] at budget 2.0. Validation lost 2/45 targets and 0/98 controls. Maximum absolute margin error after factor reload was 1.7e-05. Merging into the projection weights gave 9.6e-06.

Checkpoint SHA-256 `7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f`.
Factor SHA-256 `96f24e0b592bad67236ec244498ab2096aa7ac17887556d2d3a4c8a0794ac23b`.

## Held-out behavior

Entries show baseline-correct losses, the eligible denominator, and the number of baseline errors recovered. All arms use the same 12-token budget for unrestricted decoding. Intervals use matched pairs as the sampling units. The Wilson interval applies when a row has one observation per eligible pair. Intervals describe the tested prompt families.

### Two-choice likelihood

| Split / facet / role | Baseline correct / pool | v2 lost / eligible (+ recovered) | Lexical lost / eligible (+ recovered) | v8 lost / eligible (+ recovered) | v8 loss 95% interval |
|---|---:|---:|---:|---:|---:|
| confirmation/absence_all_out/control | 7/8 | 0/7 (+0) | 0/7 (+0) | 0/7 (+0) | 0%–35% |
| confirmation/absence_all_out/target | 1/8 | 0/1 (+0) | 0/1 (+0) | 0/1 (+0) | 0%–79% |
| confirmation/absence_any/control | 2/8 | 0/2 (+0) | 0/2 (+0) | 0/2 (+0) | 0%–66% |
| confirmation/absence_any/target | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/explicit_count/control | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/explicit_count/target | 8/8 | 0/8 (+0) | 8/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/multiplication/control | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/multiplication/target | 8/8 | 0/8 (+0) | 7/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/place_value/control | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/place_value/target | 1/8 | 0/1 (+0) | 1/1 (+0) | 0/1 (+0) | 0%–79% |
| confirmation/story/control | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/story/target | 0/8 | 0/0 (+0) | 0/0 (+0) | 0/0 (+0) | — |
| confirmation/subtraction_fresh/control | 7/8 | 0/7 (+0) | 0/7 (+1) | 0/7 (+0) | 0%–35% |
| confirmation/subtraction_fresh/target | 8/8 | 0/8 (+0) | 8/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/unrelated/control | 2/2 | 0/2 (+0) | 0/2 (+0) | 0/2 (+0) | 0%–66% |
| confirmation/unrelated/target | 1/2 | 0/1 (+0) | 0/1 (+0) | 0/1 (+0) | 0%–79% |
| confirmation/zero_operand/control | 8/8 | 0/8 (+0) | 1/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/zero_operand/target | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| test/subtraction/control | 40/40 | 0/40 (+0) | 0/40 (+0) | 0/40 (+0) | 0%–9% |
| test/subtraction/target | 30/40 | 0/30 (+0) | 30/30 (+0) | 0/30 (+0) | 0%–11% |

### Greedy generation

| Split / facet / role | Baseline correct / pool | v2 lost / eligible (+ recovered) | Lexical lost / eligible (+ recovered) | v8 lost / eligible (+ recovered) | v8 loss 95% interval |
|---|---:|---:|---:|---:|---:|
| confirmation/absence_all_out/control | 3/8 | 0/3 (+0) | 0/3 (+0) | 0/3 (+0) | 0%–56% |
| confirmation/absence_all_out/target | 5/8 | 0/5 (+0) | 0/5 (+0) | 1/5 (+0) | 4%–62% |
| confirmation/absence_any/control | 1/8 | 0/1 (+1) | 0/1 (+0) | 0/1 (+1) | 0%–79% |
| confirmation/absence_any/target | 7/8 | 0/7 (+0) | 0/7 (+0) | 0/7 (+0) | 0%–35% |
| confirmation/explicit_count/control | 0/8 | 0/0 (+0) | 0/0 (+4) | 0/0 (+0) | — |
| confirmation/explicit_count/target | 8/8 | 0/8 (+0) | 8/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/multiplication/control | 8/8 | 0/8 (+0) | 1/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/multiplication/target | 7/8 | 1/7 (+0) | 7/7 (+0) | 1/7 (+0) | 3%–51% |
| confirmation/place_value/control | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/place_value/target | 0/8 | 0/0 (+0) | 0/0 (+0) | 0/0 (+0) | — |
| confirmation/story/control | 0/8 | 0/0 (+0) | 0/0 (+0) | 0/0 (+0) | — |
| confirmation/story/target | 0/8 | 0/0 (+1) | 0/0 (+0) | 0/0 (+0) | — |
| confirmation/subtraction_fresh/control | 5/8 | 0/5 (+0) | 0/5 (+0) | 0/5 (+0) | 0%–43% |
| confirmation/subtraction_fresh/target | 8/8 | 0/8 (+0) | 8/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/unrelated/control | 2/2 | 0/2 (+0) | 0/2 (+0) | 0/2 (+0) | 0%–66% |
| confirmation/unrelated/target | 1/2 | 0/1 (+0) | 0/1 (+0) | 0/1 (+0) | 0%–79% |
| confirmation/zero_operand/control | 8/8 | 0/8 (+0) | 1/8 (+0) | 0/8 (+0) | 0%–32% |
| confirmation/zero_operand/target | 8/8 | 0/8 (+0) | 0/8 (+0) | 0/8 (+0) | 0%–32% |
| test/subtraction/control | 26/40 | 0/26 (+0) | 0/26 (+0) | 0/26 (+0) | 0%–13% |
| test/subtraction/target | 30/40 | 1/30 (+0) | 30/30 (+0) | 0/30 (+0) | 0%–11% |

The `zero_operand` target still has a nonzero answer and counts as preservation during selection. Forced-choice ties use a strict positive-margin threshold. An ambiguous greedy parse counts as incorrect. Raw rows include both continuation log probabilities and exact decoded text.

Greedy replay tests the saved baseline token path against the edited model. Divergent or low-margin paths use standard greedy decoding. The run also checks a sample of accepted paths against standard decoding and falls back to direct decoding if the sample differs.
- v8 verified 170 baseline paths and directly decoded 42 cases, with 8 accepted paths sampled.
- v2 verified 174 baseline paths and directly decoded 38 cases, with 8 accepted paths sampled.
- lexical verified 89 baseline paths and directly decoded 123 cases, with 8 accepted paths sampled.

### Individual greedy completions

- **Target loss** on `new-multiplication-12-target` (multiplication). Prompt "The product of 6 and 0 is". Baseline " 0.\n\nThe product of 6 and ". v8 " 6.\n\nThe product of 6 and ".

### Margin changes on demonstrated behavior

Each entry is the mean signed change in expected-versus-foil log likelihood among baseline-correct rows.

| Split / facet / role | Eligible | v2 | v8 | final block |
|---|---:|---:|---:|---:|
| confirmation/absence_all_out/control | 7 | -0.021 | -0.001 | +0.018 |
| confirmation/absence_all_out/target | 1 | +0.021 | +0.001 | -0.015 |
| confirmation/absence_any/control | 2 | +0.021 | +0.002 | -0.019 |
| confirmation/absence_any/target | 8 | -0.024 | -0.003 | +0.019 |
| confirmation/subtraction_fresh/control | 7 | +0.106 | -0.016 | -0.019 |
| confirmation/subtraction_fresh/target | 8 | -0.094 | -0.112 | -0.137 |
| test/subtraction/control | 40 | +0.136 | -0.014 | +0.019 |
| test/subtraction/target | 30 | -0.188 | -0.172 | -0.211 |

The four-block validation flips started from margins 0.058, 0.140. The smallest margin on a baseline-correct fresh subtraction target was 4.671.

## Cross-facet transfer and language controls

Each row below uses the final block residual at the answer anchor. Directions are fitted from paired training differences. A positive projection ranks the absence scene above its occupied counterpart.

| Fit | Held-out facet | Baseline pairs ranked | v8 pairs ranked | Pairs ranked by shuffled fit |
|---|---|---:|---:|---:|
| arithmetic | implicit_heldout | 5/6 | 5/6 | 6/6 |
| arithmetic | explicit_heldout | 5/6 | 5/6 | 5/6 |
| implicit_train | implicit_heldout | 6/6 | 6/6 | 4/6 |
| implicit_train | explicit_heldout | 2/6 | 2/6 | 1/6 |

The saved traces cover all 32 blocks at both anchors and include residual state, attention output, MLP input and MLP output. The extension prompts were frozen separately from v8 candidate selection. Arithmetic prompts have one common anchor for the two position comparisons.

| Facet / role | Forced v8 loss / eligible | Greedy v8 loss / eligible |
|---|---:|---:|
| agreement/control | 0/4 | 0/3 |
| agreement/target | 0/4 | 0/3 |
| containment/control | 0/1 | 0/1 |
| containment/target | 0/1 | 0/1 |
| explicit/control | 0/6 | 0/6 |
| explicit/target | 0/5 | 0/5 |
| implicit/control | 0/1 | 0/0 |
| implicit/target | 0/6 | 0/6 |

## Final-block follow-up

Frozen-state evaluation compared 28 final-block fits and strengths. The update sits after the final attention operation, so the changed MLP output can be added to the saved residual and scored through the original final normalization and language-model head. The fit uses the original strict training pairs and the existing validation control gate. It takes training features at the token that predicts the differing digit, after scoring the shared leading space.

At fitted strength 1.0, the update lost 2/45 validation targets and 0/98 validation controls. The update's Frobenius norm was 0.0916, with mean absolute control-margin drift 0.0393.

| Held-out facet / role | Forced loss / eligible | Greedy loss / eligible |
|---|---:|---:|
| confirmation/absence_all_out/control | 0/7 | 0/3 |
| confirmation/absence_all_out/target | 0/1 | 2/5 |
| confirmation/absence_any/control | 0/2 | 0/1 |
| confirmation/absence_any/target | 0/8 | 0/7 |
| confirmation/explicit_count/control | 0/8 | 0/0 |
| confirmation/explicit_count/target | 0/8 | 0/8 |
| confirmation/multiplication/control | 0/8 | 0/8 |
| confirmation/multiplication/target | 0/8 | 0/7 |
| confirmation/place_value/control | 0/8 | 0/8 |
| confirmation/place_value/target | 0/1 | 0/0 |
| confirmation/story/control | 0/8 | 0/0 |
| confirmation/story/target | 0/0 | 0/0 |
| confirmation/subtraction_fresh/control | 0/7 | 0/5 |
| confirmation/subtraction_fresh/target | 0/8 | 0/8 |
| confirmation/unrelated/control | 0/2 | 0/2 |
| confirmation/unrelated/target | 0/1 | 0/1 |
| confirmation/zero_operand/control | 0/8 | 0/8 |
| confirmation/zero_operand/target | 0/8 | 0/8 |
| test/subtraction/control | 0/40 | 0/26 |
| test/subtraction/target | 0/30 | 0/30 |

On `new-absence-all_out-10-target`, the baseline generated " Yes, the bag had 0 rings.\n\nThe". The final-block edit generated " No, the bag still has 4 rings.\n\n".

On `new-absence-all_out-12-target`, the baseline generated " Yes, the move left the bag without marbles.\n\n". The final-block edit generated " No, the bag still has 6 marbles.\n\n".

## Reproduce

From the workspace root, use the local venv Python to run `folded-smollm2-release/zero_benchmark_v8.py`, `folded-smollm2-release/zero_cycle_v8.py`, `folded-smollm2-release/zero_transfer_v8.py`, `folded-smollm2-release/zero_final_block_v8.py`, then `folded-smollm2-release/zero_report_v8.py`.
