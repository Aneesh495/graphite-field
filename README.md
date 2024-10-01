# Graphite Field

Graphite Field is a local text-to-pencil studio. It turns short prompts into layered strokes that can be inspected, erased, replayed and redrawn inside a protected region. A CPU-trained planner and stroke model are available alongside a procedural reference engine.

## Install and draw

Use Python 3.12 on macOS or Linux. Download all published assets into one directory from the [preview release](https://github.com/Aneesh495/graphite-field/releases).

```sh
shasum -a 256 -c SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ./graphite_field-0.1.0rc2-py3-none-any.whl
# macOS
python -m pip install torch==2.8.0
# Linux CPU instead
# python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
graphite serve --checkpoint graphite-field-local-47.pt
```

Open [the local studio](http://127.0.0.1:8711). Select **Redraw region**, draw the edit rectangle, and use **Keep out** to pin a smaller rectangle. Change **New shadow**, then apply the edit. **Replay** shows construction next to a scrubbed drawing. **Print** downloads PNG, PDF, SVG centerlines or the editable JSON. Starting without `--checkpoint` uses the reference engine.

```sh
graphite generate 'one sphere at left, one vase at 0.75,0.60. Rough paper. Shadows down-right. Sign reads "FIELD 2".' \
  --seed 42 --checkpoint graphite-field-local-47.pt -o runs/study.json
graphite render runs/study.json --width 2400 --height 1920 --dpi 300 -o runs/study.pdf
graphite demo --checkpoint graphite-field-local-47.pt --out runs/moonlit
```

The prompt grammar supports one to six instances of sphere, cube, cone, lamp, vase, pine, house and figure. Specify a named location or normalized coordinates, front, three-quarter or overhead viewpoint, paper grain, pencil softness and shadow direction. Add one `Sign reads "FIELD 2"` clause for editable uppercase pencil lettering along the bottom margin. Signs accept up to 24 ASCII letters, digits, spaces and `& ' ! ? . + -`. The browser fields override the corresponding prompt defaults. Saved strokes render without PyTorch. Learned redraws require the exact original checkpoint.

## How it works

The planner predicts a local silhouette mask, depth and mark density for each user-specified subject slot. The causal decoder generates quantized contour and hatch windows with medium attributes and lift events. The compositor guides contours with predicted occupancy and clips ruled hatch segments against the same mask. Construction marks, grain, cast shadows and smudge are explicit reference operations.

The renderer uses stable paper grain, bounded graphite deposition and tile-local smudge diffusion. Drawings retain original strokes and carry rectangular patches. Each patch can contain protected rectangles. Undo follows the parent snapshot and a new edit from an earlier snapshot creates a branch.

[Architecture diagrams](docs/architecture/README.md) · [Data and evidence](docs/research.md) · [Operator runbook](docs/operator.md) · [Walkthroughs](docs/walkthroughs/README.md) · [Decision records](docs/decisions/README.md)

## Preview coverage

The release evidence checks 400 canvas cases and 320 frozen prompts, including 32 editable lettering checks. It includes three synthetic training seeds from random initialization, a simple autoregressive decoder ablation, a Quick, Draw! decoder transfer experiment, and a machine-reproduced moonlit region edit. The prompt suite's slot adherence measures the constrained parser. The held-out mask and stroke metrics use synthetic recipe groups. The blind review pack contains 32 pairs and zero submitted ratings.

Paired detailed artist data, held-out human artists and blind quality scores remain open. SVG preserves the geometry of the original construction and contour centerlines. PNG and PDF preserve the graphite result including patches and erasure.

## Develop and verify

```sh
python -m pip install -e .
make test
make train
make acceptance
make verify
```

Install PyTorch first for training and acceptance. Use a fresh output directory when repeating a campaign. The published [GitHub Actions workflow](.github/workflows/release.yml) builds and tests the release from the source commit, stages it as a draft, checks hosted asset hashes and publishes a prerelease.
