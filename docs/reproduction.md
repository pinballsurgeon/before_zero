# Reproduction

## Runtime

The recorded experiment used Python 3.13, FP32 model arithmetic, and four CPU threads. The base weights are stored in BF16 upstream. The package loads the pinned snapshot, checks the weight digest, and disables remote model code. Public inference needs only PyTorch, Transformers, and Safetensors.

Set `PROJECT_ZERO_BASE` to the local snapshot directory before running research or architecture scripts. Use a separate checkout or keep the recorded result tree under version control, since the commands below write their versioned result directories.

```sh
python -m pip install ".[research,figures]"
export PROJECT_ZERO_BASE=/path/to/SmolLM2-360M
python research/zero_atlas_v9.py
python research/zero_atlas_guard_v9.py
python research/zero_language_probe_v9.py
python research/zero_language_probe_v9.py --bridge
python research/zero_nonnumeric_v9.py
python research/zero_exploded_atlas_detail.py
python research/figures.py
python research/build_paper.py
```

In PowerShell set `$env:PROJECT_ZERO_BASE = "C:/path/to/SmolLM2-360M"`. The run order matters. The guard consumes the original factors. The language audits consume the guarded factors. Optimizer replay uses saved activations and compares against six stored snapshots.

```sh
python notebooks/build_project_zero_weight_atlas.py --execute
python notebooks/build_zero_exploded_weights.py
```

The notebooks use Plotly with inline JavaScript. The weight atlas also reads the base down-projection tensor to show actual baseline values. The exploded notebook runs from the recorded small artifacts and does not load the base.

## Historical evidence

[Run ledger](early-runs.md) records the progression from the v1 no-op through v8. Archived v1–v7 files are result evidence. The runnable v8 chain starts with the archived v7 prompt pool.

```sh
python research/zero_benchmark_v8.py
python research/zero_cycle_v8.py
python research/zero_final_block_v8.py
python research/zero_transfer_v8.py
python research/zero_report_v8.py
```

## Files

| Artifact | Contents |
| --- | --- |
| [checkpoints](../checkpoints) | Small original and guarded factor pairs with digests and base revision |
| [v8 evidence](../results/smollm2-360m-zero-v8) | Archived parse replay, validation grid, causal controls, held-out outcomes, and transfer traces |
| [v9 evidence](../results/smollm2-360m-zero-v9) | Fit states, development results, original held-out test, guard calibration and fresh confirmation, language audits, and recorded geometry |
| [figures](../figures) | Static comparisons and machine-readable outcome totals |
| [Hugging Face staging](../huggingface) | Model card and both checkpoint variants for upload as one artifact repository |

The technical report specifies the calibration and confirmation split. Comparisons count only baseline-correct rows for the reported loss rate. The raw manifests and outputs also preserve baseline errors, edited recoveries, and ambiguous generations.
