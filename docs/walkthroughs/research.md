# Repeat the preview evidence campaign

From the repository, install the project and CPU PyTorch, then run `make train`, `make acceptance` and `make verify`. Compare `runs/training/local-11.json` to the same-seed `simple-11.json`. Read the author and source group fields in `corpus.json` before interpreting the metric differences.

[The corpus](../../graphite_field/corpus.py) freezes the split and prompt suite. [The trainer](../../graphite_field/train.py) records optimizer steps, the initial weight digest and held-out scores. [Evidence capture](../../graphite_field/evidence.py) records the 400 edited canvases, prompt outcomes, performance readings and 32 paired images.
