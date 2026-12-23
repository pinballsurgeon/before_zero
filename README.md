# Before Zero 1.0

A rank-one edit to SmolLM2-360M weakens zero as a subtraction result. The original and guarded factors target the final MLP down projection. The repository includes the inference loader, evaluation records, and figure sources.

[Hugging Face checkpoint](https://huggingface.co/polartown/before_zero_1.0) ? [Pinned checkpoint revision](https://huggingface.co/polartown/before_zero_1.0/tree/867a303767c29192e8010fe4bb6d304943a340c9) ? [Published paper](https://doi.org/10.5281/zenodo.25550384) ? [Illustrated PDF](Before-Zero-1.0.pdf) ? [Technical report](paper.md)

Before Zero 1.0 focuses on zero-result subtraction in SmolLM2-360M. Future concept studies can use the same repository with separate checkpoints, prompt manifests, and evaluations.

![Greedy confirmation and fixed-prefix probabilities](figures/outcomes.png)

| Held-out greedy evaluation | Previously correct zero-result answers lost | Previously correct protected answers lost |
| --- | ---: | ---: |
| Original edit, test | 27/28 | 15/58 |
| Original edit, fresh confirmation | 12/12 | 6/32 |
| Guarded edit, fresh confirmation | 12/12 | 1/32 |

The guard was fitted using non-subtraction controls from the original test. The comparison between patches uses a separate 72-prompt confirmation set. A further nonnumeric audit found two target reversals in two-choice scoring and zero in greedy generation. All 48 greedy answers began with “No” on both arms. [Paper](paper.md) · [Raw results](results/smollm2-360m-zero-v9) · [Checkpoint card](huggingface/README.md)

## Run

Use Python 3.11 or newer. Download the pinned base snapshot and supply its local path.

```sh
python -m pip install .
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('HuggingFaceTB/SmolLM2-360M', revision='f8027fd0eaeea54caa13c31d31b9fdc459c38b49'))"
project-zero /path/to/SmolLM2-360M checkpoints/guarded
```

The default prompt fixes the equation prefix and compares the continuations ` 0` and ` 1`. Supply repeated `--candidate` arguments to change the comparison. Leading spaces in candidates are part of the scored text.

```python
from project_zero import load, predict

model, tokenizer = load("/path/to/SmolLM2-360M", "checkpoints/guarded")
prompt = "What is 181 minus 181? Give a number. Answer: 181 minus 181 is"
print(predict(model, tokenizer, prompt, [" 0", " 1"], 12))
```

Inference reads local files and checks the base and factor digests. Each patch is a Safetensors factor pair and a manifest. Apply the guarded patch or the original patch to the pinned base.

![Original and guarded updates in block 31](figures/weight-edits.png)

## Reproduce

[Experiment sequence and artifact inventory](docs/reproduction.md) · [Weight and behavior notebook](notebooks/project_zero_weight_atlas_360m.ipynb) · [Exploded weight notebook](notebooks/project_zero_exploded_weights.ipynb)

```sh
python -m pip install ".[research,figures]"
python research/figures.py
python notebooks/build_zero_exploded_weights.py
```

The base model is [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M). The related [folded SmolLM2 package](https://github.com/pinballsurgeon/MoEL_Smollm2_folded) studies a separate 135M attention-projection intervention.
