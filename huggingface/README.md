---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-360M
pipeline_tag: text-generation
library_name: transformers
tags:
- model-editing
- safetensors
- arithmetic
---

# before zero

Rank-one edits for the final MLP down projection in SmolLM2-360M. This artifact contains original and guarded factors. Each variant stores 3,520 FP32 scalars in Safetensors.

| Variant | Factor path | Fresh greedy zero targets lost | Fresh greedy protected answers lost |
| --- | --- | ---: | ---: |
| Original | [original](original) | 12/12 | 6/32 |
| Guarded | [guarded](guarded) | 12/12 | 1/32 |

Denominators contain baseline-correct cases. The guard used non-subtraction controls from the original test for calibration. Fresh confirmation used separate prompts. The measured effect concerns zero-result subtraction. Tests of nonnumeric absence yielded weaker evidence.

## Load

Use the factor loader from [before zero](https://github.com/pinballsurgeon/before_zero). The model files in this artifact are patch factors. The base checkpoint comes from `HuggingFaceTB/SmolLM2-360M` at revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`.

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from project_zero import BASE_REPO, BASE_REVISION, load

base = snapshot_download(BASE_REPO, revision=BASE_REVISION)
model, tokenizer = load(base, Path("/path/to/downloaded/factors") / "guarded")
```

The loader checks the base and factor digests and merges the rank-one update in FP32. [Report and evaluation source](https://github.com/pinballsurgeon/before_zero/blob/main/paper.md)
