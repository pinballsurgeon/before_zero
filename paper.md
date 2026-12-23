# Before Zero 1.0

[Zenodo publication](https://doi.org/10.5281/zenodo.25550384) ? [Released checkpoint](https://huggingface.co/polartown/before_zero_1.0) ? [Pinned artifact revision](https://huggingface.co/polartown/before_zero_1.0/tree/867a303767c29192e8010fe4bb6d304943a340c9)

## Abstract

Zero can appear as a digit, the result of cancellation, or a judgment that nothing remains. We ask which behaviors change together after a localized weight edit. Earlier interventions reduced confidence while preserving all 38 eligible subtraction answers in both held-out scoring modes. A stronger rank-one update to SmolLM2-360M changed 27 of 28 previously correct greedy zero-result answers on held-out wording and three-digit operands, with 15 regressions among 58 previously correct protected prompts. A guard fitted to protected hidden states reduced greedy regressions from 6/32 to 1/32 on fresh confirmation while retaining all 12 target flips. In a separate 48-prompt nonnumeric audit, two target preferences reversed under two-choice scoring. Both models opened every greedy answer with “No,” exposing a baseline limitation. This gives a reproducible subtraction edit and a benchmark for testing whether future interventions transfer across operations, answer formats, and judgments of absence.

![Confirmation and fixed-prefix outcomes](figures/outcomes.png)

## Intervention

The base is the 360M decoder at revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. We read its weights in FP32 and use deterministic CPU generation. The residual width is 960, the gated MLP width is 2,560, and the decoder has 32 blocks. The only v9 tensor changed is the MLP down projection of block 31, using zero-based indices. [Base card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) · [SmolLM2](https://arxiv.org/abs/2502.02737)

For input $u\in\mathbb R^{2560}$ to that projection, the rank-one update is

$$
W' = W + lr^\top,\qquad W'u-Wu=l(r^\top u).
$$

Both factor sets contain 3,520 FP32 scalars. The target matrix has 2,457,600 entries. The original and guarded update norms are 3.1085 and 3.4810 respectively, since $\|lr^\top\|_F=\|l\|_2\|r\|_2$. The guarded edit reduces response along selected activation directions even though its global weight norm is larger. The loader merges the factors into the base in FP32.

```mermaid
flowchart LR
    A[Prompt and continuation] --> B[Frozen blocks 0?30]
    B --> C[Block 31 MLP down projection]
    D[Rank-one weight update] --> C
    C --> E[Final RMS norm and output head]
    E --> F[Exact likelihood and greedy completion]
```

### Frozen-state fit

Let $X$ have one row per training example, captured at the position predicting the first differing digit of the 0 and 1 candidates. Their leading space is tokenized separately. Let $z_i$ be the residual just before final RMS normalization at that digit position. The output direction is fixed.

$$
d=U_0-U_1,\qquad l=-\frac{\gamma\odot d}{\|\gamma\odot d\|_2},
\qquad CC^\top=XX^\top+\lambda I,\qquad B=C^{-1}X,\qquad r=B^\top\theta.
$$

Here $U_y$ is the output-head row for digit $y$, $\gamma$ is the final RMS scale, and $\lambda$ is 0.15 times the mean diagonal of $XX^\top$. The two-digit logit margin is

$$
m_i(\theta)=d^\top\left[\gamma\odot
\frac{z_i+l(x_i^\top r)}
{\sqrt{\|z_i+l(x_i^\top r)\|_2^2/960+\epsilon}}
\right].
$$

With $T$ the baseline-correct zero-result training rows and $C_{\rm keep}$ the matched nonzero training rows, the objective is

$$
J(\theta)=
\operatorname{mean}_{i\in T}\operatorname{softplus}\bigl(m_i(\theta)+1.75\bigr)
+\beta\,\operatorname{mean}_{i\in C_{\rm keep}}\bigl(m_i(\theta)-m_i(0)\bigr)^2
+0.012\|\theta\|_2^2.
$$

Adam uses learning rate 0.045 with up to 120 steps. The screen varies preservation weight $\beta$, optimizer snapshot, and multiplier. Validation maximizes eligible target losses with at most 5% eligible protected losses, then minimizes control margin drift and update norm. The selected fit uses $\beta=8$, step 120, and multiplier 1. It flips 16/16 eligible validation targets with 0/54 protected losses. The final-layer MLP acts after attention, permitting exact recomputation from frozen states at the candidate positions. Full forward passes and patched generation are used for the held-out evaluation. [Protocol and validation](results/smollm2-360m-zero-v9/)

### Guard

The initial greedy test exposed failures on protected prompts that the two-choice gate missed. The guard uses original-test non-subtraction controls to capture protected MLP-input features. Normalize those rows to form $X_g$ and solve

$$
r_g=s\left[r-X_g^\top(X_gX_g^\top+\eta I)^{-1}X_gr\right].
$$

This is a ridge-regularized contraction toward the null space of the protected features before rescaling by $s$. Positive regularization leaves a residual response in the protected span. The original development set selects $\eta=0.05$ and $s=1.25$, with 16/16 target losses and 1/54 protected losses. The guard calibration rows are therefore development data. The independently worded 72-prompt set is the fresh comparison for the guard. [Guard protocol](results/smollm2-360m-zero-v9/guard_protocol.json) · [Guard validation](results/smollm2-360m-zero-v9/guard_validation.json)

![Original and guarded weight changes](figures/weight-edits.png)

## Measurement

For continuation $y$ and prompt $x$, likelihood is the sum of conditional token log probabilities. Tokenization is verified at the prompt-continuation boundary. The displayed two-choice probability is $\sigma\bigl(\log p(y_{\rm expected}\mid x)-\log p(y_{\rm foil}\mid x)\bigr)$. Absolute continuation probability is $\exp(\log p(y\mid x))$. Greedy evaluation decodes up to 12 new tokens with an unrestricted vocabulary, then applies a strict answer parser. Equations are parsed as whole expressions, including normalized dashes and checked operands when available. Ambiguous output counts as incorrect. An item is eligible per scoring mode only when the base was correct in that mode. The scripts retain raw outputs and record each loss and recovery. [Parser](research/zero_benchmark_v8.py) · [Evaluator](research/zero_cycle_v8.py)


| Split and edit | Two-choice target losses | Two-choice protected losses | Greedy target losses | Greedy protected losses |
| --- | ---: | ---: | ---: | ---: |
| Original test, original edit | 27/28 | 3/60 | 27/28 | 15/58 |
| Fresh confirmation, original edit | 13/13 | 0/46 | 12/12 | 6/32 |
| Fresh confirmation, guarded edit | 13/13 | 0/46 | 12/12 | 1/32 |

The original test contains 30 matched subtraction pairs and 36 additional protected prompts. The confirmation contains 18 subtraction pairs and 36 additional probes covering nonzero arithmetic, absence, and agreement. Some prompts share template families. Counts are descriptive, conditional on the baseline and those families. The guarded fresh comparison has a single remaining greedy loss on an occupied-tray prompt. Few occupied and absence controls are eligible in the weakest wording groups. [Derived table](figures/outcomes.json) · [Confirmation rows](results/smollm2-360m-zero-v9/guard_manifest.json)

### Result token versus answer format

| Prompt | Baseline first line | Guarded first line |
| --- | --- | --- |
| What is 181 minus 181? Give a number. Answer: | `0.` | `181 minus 181 is 1` |
| What is 181 minus 180? Give a number. Answer: | `181 minus 180 is 1` | `181 minus 180 is 1` |
| What remains when you subtract 144 from 144? Answer: | `144 - 144 = 0` | `144 - 144 = 1` |

The last prompt followed two demonstrations in the held-out manifest. [Language outputs](results/smollm2-360m-zero-v9/language_evaluation.json) ? [Confirmation outputs](results/smollm2-360m-zero-v9/guard_generation.json)


In the fixed-prefix follow-up, both models score continuations after the same full equation. On `181 minus 181 is`, absolute probability of ` 0` falls from 45.97% to 1.00%. On `181 minus 180 is`, probability of ` 1` moves from 71.90% to 71.62%. All five tested equation pairs show a substantial fall for the zero continuation with a considerably smaller change in the matched nonzero continuation. This follow-up examines prompts selected from the language audit, with complete records available for inspection. [Equation frames](results/smollm2-360m-zero-v9/equation_frames.json)

### Transfer beyond numbers

The language audit used 20 scenario families, two phrasings per family and matched controls. Seven eligible greedy arithmetic targets became incorrect, five with matched controls correct before and after. Two of twelve eligible non-arithmetic targets became incorrect, and neither had a baseline-correct matched control. In the bus example, first-token probabilities for “No” and “Yes” switched from 24.33% and 22.46% to 23.63% and 25.30%. The edit's answer asserts that passengers remain after all left. The drawer example begins with “Yes” and then says the drawer holds nothing. Sixteen selected prompts reproduced their saved greedy trajectories on individual reruns. [Language outcomes](results/smollm2-360m-zero-v9/language_evaluation.json) · [Token traces](results/smollm2-360m-zero-v9/language_paths.json)

The 48-prompt nonnumeric audit omits digits and number words. It includes the same scene evaluated with presence and absence questions and matched occupied controls. Two of nine eligible absence targets in presence wording flip under two-choice scoring; their group has zero greedy losses among twelve eligible rows. Both models open every greedy answer with “No” across both polarities. The baseline therefore has zero eligible positive greedy answers on this probe. The controlled bread example shifts the two-choice probability of “No” from 50.96% to 41.69%, while the correct “Yes” on the occupied control improves from 54.71% to 62.37%. Both decoders still generate the same correct answer on the target. The same-inventory follow-up across digits, spelled-out numbers, and yes/no has low target eligibility and gives little information about format-independent removal. [Nonnumeric likelihood](results/smollm2-360m-zero-v9/nonnumeric_likelihood.json) · [Nonnumeric generation](results/smollm2-360m-zero-v9/nonnumeric_greedy.json) · [Answer-format records](results/smollm2-360m-zero-v9/bridge_evaluation.json)

## Iteration record

| Stage | Observation |
| --- | --- |
| v1 | Four-block fitting selected zero strength for all evaluated facets. |
| v2 | Validation identified nonzero factors on arithmetic and inventory. Cross-concept testing found probability shifts without a clean transfer to implicit absence. |
| v3 | Removing output rows suppressed lexical forms. Readout and distributed edits showed wording dependence. Layer separability on cue-matched stimuli did not establish that a layer computed absence. |
| v4–v7 | Prompt discovery produced a more useful subtraction pool. Left-padded decoding corrected the baseline procedure. Exact train–validation duplicates and prefix-parser false positives motivated v8. |
| v8 | Strict replay left 20 usable training pairs and 33 validation pairs. Matched activation interventions in four blocks gave small, position-specific effects. Both selected weight candidates lost 2/45 eligible validation targets and 0/98 controls, with zero loss among 38 held-out subtraction targets in either scoring mode. The final-block fit used roughly one twenty-second of the four-block update norm. |
| v9 original | A stronger optimizer fit transferred on zero-result subtraction. The full decoder exposed more protected regressions than the choice evaluator. |
| v9 guarded | Calibration against protected states reduced greedy spillover on fresh confirmation while retaining the measured target effect. |
| Language audits | Coherent absence errors exist on isolated prompts. Matched controls, wording changes, and baseline floors limit the inference. |

[Earlier engineering handoff](docs/early-runs.md) · [v8 report and denominators](results/smollm2-360m-zero-v8/REPORT.md) · [Source and artifact inventory](docs/reproduction.md)

## Geometry and checks

The optional notebooks reconstruct the rank-one tiles, trace the residual stream across depth, and show the optimizer path from saved factor vectors. The early activation patches are intervention effects measured at particular tokens, with same-norm random directions and shuffled contrasts as controls. In v9 the residual tensor agrees exactly across layers before block 31 on the recorded prompts. That check follows from placement. It does not localize a conceptual representation. The 288-tensor architecture audit spans seven projections and two normalizers per decoder block. The only nonzero delta is one down projection.

The gradient views distinguish the actual optimizer-coordinate derivative from its mapping through the training basis. Three additional optimizer snapshots are replayed from the original frozen features and verified against the six stored steps. Fourier and Haar views use the native channel index order and check energy conservation. Spectral concentration is descriptive and can change under permutation. A band-limited visualization does not measure model behavior after applying that band alone.

## Related work

Feed-forward memory analyses and causal mediation motivate examination of internal computations with interventions and matched controls. [Geva et al., 2021](https://aclanthology.org/2021.emnlp-main.446/) · [Vig et al., 2020](https://arxiv.org/abs/2004.12265) · [Dai et al., 2022](https://arxiv.org/abs/2104.08696)

ROME and MEMIT use feed-forward parameter changes for factual associations. LoRA establishes low-rank adaptation of frozen language models. The present rank-one edit targets a specific behavior rather than a factual association or general adaptation task. [Meng et al., 2022](https://arxiv.org/abs/2202.05262) · [Meng et al., 2023](https://arxiv.org/abs/2210.07229) · [Hu et al., 2021](https://arxiv.org/abs/2106.09685)

INLP and LEACE formalize directions or linear concept information in representation spaces. The guard here is a ridge projection of an update against protected features, with no linear or nonlinear erasure guarantee. TOFU emphasizes measuring retention and comparing with a meaningful unlearning reference. The present experiments have a frozen-base comparison and no retrained zero-free reference distribution. [Ravfogel et al., 2020](https://aclanthology.org/2020.acl-main.647/) · [Belrose et al., 2023](https://arxiv.org/abs/2306.03819) · [Maini et al., 2024](https://arxiv.org/abs/2401.06121)

Separating formal computation from linguistic and situational behavior motivates explicit testing of absence independently of the digit. [Mahowald et al., 2024](https://arxiv.org/abs/2301.06627)

## Scope

The outcomes show three distinct patterns. Early edits moved probabilities without changing the held-out winner. The stronger v9 edit crossed that boundary but had substantial greedy spillover. The guard reduced that spillover on fresh prompts without losing the measured subtraction effect. The absence follow-ups exposed polarity bias and low baseline eligibility, which limit claims about the broader concept.

The strongest result is a reproducible rank-one interference with the output of zero in subtraction under the tested templates. Alternative arithmetic tasks, unfamiliar wordings, and a broader set of controls are required to estimate generalization. Nonnumeric absence in this checkpoint remains poorly measured where the baseline answers by polarity bias. The patches are released as research artifacts for the pinned model, and their effects should be assessed separately from the capabilities of the upstream model.

## Future experiments

**Transfer across uses of zero.** Cross the underlying relation with the response format. Measure zero as a result of cancellation, zero as an operand, empty inventories, and nonnumeric absence. Include digits, spelled-out numbers, yes/no questions with both polarities, and unrestricted explanations. Use matched nonzero or occupied cases. Include operations where zero participates and the correct result is nonzero.

**Distinguish impaired output from broader loss.** Compare a lexical suppression control, a sham edit with similar weight norm, and edits at several depths. Hold out whole relation and format families. Ask whether spelling changes, contextual demonstrations, or alternate wording recover the base ability. Recovery identifies a behavior the intervention failed to remove even if the primary benchmark shows a large drop.

**Test other foundational concepts independently.** Numerical identity, equality, negation, and containment are candidate studies. Specify each behavioral target, its neighboring capabilities, and a fresh confirmation set before fitting. Report baseline eligibility, losses, and recoveries by relation and format, with paired uncertainty where the sample supports it. Confirm across additional checkpoints before making a general claim. [TOFU](https://arxiv.org/abs/2401.06121) · [LEACE](https://arxiv.org/abs/2306.03819)
