# Release record

The GitHub repository is the source for code, the paper, prompts, figures, raw evaluations, and local patch manifests. [Before Zero 1.0](https://huggingface.co/polartown/before_zero_1.0) publishes the contents of [huggingface](../huggingface/) as one model repository. The verified snapshot is [867a303](https://huggingface.co/polartown/before_zero_1.0/tree/867a303767c29192e8010fe4bb6d304943a340c9). Both variants use the base revision in their manifests. The upload bundle should retain the directory names `original` and `guarded`.

For a paper revision, cite the Git commit containing the record and the pinned Hub revision above. Cite the upstream SmolLM2 model card and paper separately. A future archival deposit can link those revisions and include the recorded evaluation tree.

## Local release validation

```sh
python -m pip wheel . --no-deps
python -m pip install ".[research,figures]"
python research/verify_release.py --base "$PROJECT_ZERO_BASE" --notebooks
```

The live check compares fixed-prefix continuation scores for a zero target and matched nonzero control against the saved evaluation. The notebook check executes cells and exports local HTML. The HTML is a generated artifact and is ignored by Git.
