# Earlier 360M runs

## What the runs established

| Run | Measured result | Engineering interpretation |
|---|---|---|
| v1 four-block Zero fit | Blocks 20, 24, 27, 29. Validation selected strength zero for subtraction, inventory, and place value. | The saved factor file is a no-op. |
| v2 four-block fit with baseline-correct losses | Separate validation trials selected subtraction strength 8 and inventory strength 4, flipping 4/7 and 2/2 eligible targets respectively, with no previously correct matched controls lost in those individual trials. Place value had no eligible validation targets. Combined edit left reported held-out accuracy unchanged. | A real nonzero weight candidate exists. The original test was partly at floor, and aggregate accuracy alone cannot establish paired preservation. The JSON field called selected contains first-layer factor norms, so read actual strengths from the sweep logs/trials. |
| v2 cross-concept audit | 58 two-choice probes. Correct Zero answer probability fell 7.4 percentage points on average, with 0 correct-to-wrong flips on Zero or implicit absence. Agreement stayed 11/12 overall while one answer regressed and another improved. | Weak explicit suppression with little evidence of implicit transfer. Report individual regressions. |
| v3 lexical ablation | Zeroed output rows associated with forms of 0, zero, none, nothing, empty. One empty completion fell from 29% to near zero. The model still answered No to implicit absence questions. | Use as a lexical suppression control. Input embeddings were preserved by using a separate output readout for this experiment. |
| v3 readout sweeps and transfer audit | Eight fits at four strengths. Winner flipped 4/4 eligible absence answers on novel objects under familiar wording and 0/4 when wording changed, even with familiar objects. One unrelated correct answer regressed. | The effect transferred across nouns and failed across templates. Replacing “box” with “basket” alone is a weak generalization test. |
| v3 ten feedback refits | Round 8 reduced validation occupied-answer margin drift from 1.22 to 0.51 while maintaining 4/4 target flips. Novel wording remained at 0/4 and one unrelated control regressed. Protected paraphrase refits also failed on jointly new wording and objects. | More refits improved familiar-set metrics without fixing transfer. |
| v3 two-block internal MLP feedback | Ten rounds produced no correct-to-wrong absence flip on paraphrased validation. Selection returned the base model. | Held-out rows describe the selected baseline. They do not measure how rejected candidates behaved. |
| v3 six-block scene edit | Blocks 3, 9, 15, 21, 27, 31. Strong distributed arm flipped one eligible validation absence answer and 0/6 test answers. Its two test flips corrected occupied scenes. All six occupied test scenes were already wrong at baseline. | Comparing distributed and late-only edits is useful, but the strong arm used a different total dose and cannot isolate layer distribution. Occupied preservation had no eligible cases. |
| v3 layer geometry | An absence/occupied direction ranked all examples correctly in the small held-out sample after one block. | Prompts said “empty” vs “full of coins.” This establishes separability on those stimuli. It does not locate causal computation of absence. |
| v4 baseline probes | Left-padded generation identified viable arithmetic, an inventory pair, and an empty/occupied yes/no pair. | Discovery pool. The initial right-padded generation audit is invalid as a baseline estimate. |
| v5 mixed 120-pair pool | 55 apparent paired passes represented only 14 unique pairs. Of those 55 rows, 25 were subtraction, 20 multiplication, and 10 inventory. | Deduplicate, fix the mislabeled subtraction facet, and reparse generations. |
| v6 unique subtraction pool | 21/40 train, 10/40 validation, 28/40 test apparent paired passes. | Validation wording produced a steep baseline imbalance. |
| v7 balanced subtraction pool | 23/40 train, 25/40 validation, 27/40 test apparent paired passes. Train and validation share three prompt forms. Test uses four distinct forms. | Starting pool for the focused rewrite. Numbers overlap across splits, so this measures wording transfer with some shared operands. |

### Evaluation corrections to carry forward

1. The v4 four-choice layer scan reports final empty accuracy **0/18** and occupied accuracy **18/18** on test. An earlier summary claimed some empty successes at the final layer. The saved final rows take precedence. Applying the output head to intermediate states is a diagnostic readout, and the resulting scores are separate from actual final model behavior.
2. Earlier messages alleged reversed labels and string-to-integer conversion failures without identifying a matching fault in the inspected polarity script. That script calculates a Boolean label using `empty == ask_empty`. Treat the confirmed issues as candidate construction, case coverage, decoding, and prompt bias.
3. v5–v7 used prefix matching. Expected `1` accepted `100 coins`. An echoed operand such as `4 times one is` was also counted. The v8 audit retains the archived parse decisions and records strict scores separately.
4. Use left padding for batched decoder-only generation and an attention mask. For likelihood scoring, check the token boundary on the full prompt plus continuation. Score the entire candidate continuation, including space and digits when tokenized separately. Record row-specific candidates, raw generations, and parse decisions.
5. Report all cases and a clearly labeled baseline-correct cohort. Track correct → wrong, wrong → correct, and unchanged outcomes. A cohort conditioned on baseline success estimates impairment of demonstrated behavior, and its denominator must travel with the result.

## Artifact index

- [v1 no-op result](../results/smollm2-360m-zero-v1/)
- [v2 validation grid and held-out scores](../results/smollm2-360m-zero-v2/results.json)
- [v2 loadable factors](../results/smollm2-360m-zero-v2/zero_360m.safetensors)
- [Cross-concept audit](../results/smollm2-360m-zero-v3/cross_concept_audit.json)
- [Wording and object transfer audit](../results/smollm2-360m-zero-v3/implicit_transfer_audit.json)
- [Distributed scene edit](../results/smollm2-360m-zero-v3/distributed_scene_edit.json)
- [Representation scan](../results/smollm2-360m-zero-v3/layer_geometry.json)
- [Initial baseline prompt discovery](../results/smollm2-360m-zero-v4/baseline_prompt_search.json)
- [Latest 120-pair pool](../results/smollm2-360m-zero-v7/balanced_baseline_candidates.json)
- [v8 prompt manifest](../results/smollm2-360m-zero-v8/manifest.json), [held-out evaluation](../results/smollm2-360m-zero-v8/evaluation.json), [four-block factors](../results/smollm2-360m-zero-v8/zero_360m.safetensors), and [final-block factors](../results/smollm2-360m-zero-v8/zero_360m_final_block.safetensors)
