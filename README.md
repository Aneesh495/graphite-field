# Graphite Field

Graphite Field is a local text-to-pencil studio. It turns short prompts into layered strokes that can be inspected, erased, replayed and redrawn inside a protected region. A CPU-trained planner and stroke model are available alongside a procedural reference engine.

## Browser reference studio

The Pages build runs the same original Python reference engine in a local WebAssembly worker (Pyodide), with no learned checkpoint, remote inference, or drawing upload. Generation, strokes, protected redraw, replay, undo and downloads use the native Python representation; history is limited to the open tab. Save editable JSON before closing. The browser runtime uses its bundled NumPy and Pillow versions; the native CLI remains the authoritative learned-engine and high-resolution workflow.

Build locally with `python tools/build_pages.py`; serve `build/pages` using a static HTTP server. The build verifies fixed runtime SHA-256 digests and includes only the reference source, not corpora or checkpoints.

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

### Audit synthetic mask generalization

Run `python -m graphite_field audit-corpus` (or `graphite audit-corpus`) without
PyTorch to inspect silhouette similarity at the model's 24×24 resolution.
The report enumerates every frozen validation/test recipe and records its
nearest same-subject/view training mask, exact intersection/union pixel counts
and whether the existing full-target hash exclusion applies. Summaries exclude
those full-target duplicates, as the training campaign already does.

The audit also computes two inference-time, recipe-uniform training-only
baselines: a global majority mask and a majority mask conditioned on the
known subject and view. Ties are background. The nearest-mask figure is
**target-aware diagnostic similarity, not a predictive baseline**. The
majority baselines use the entire set of possible training recipes equally,
not the campaign's randomly sampled configurations; the resulting scores
are not directly comparable to its checkpoint metrics. Identical silhouettes
do not imply duplicate pressure, hatch/stroke annotations, or data leakage
outside the declared synthetic domain. They do reveal how much low-resolution
shape information the held-out split shares with training.

To distinguish **new recipe variants** from **new subject transfer**, run
`python -m graphite_field audit-subject-transfer`. It compares the same
held-out test recipes at 24×24 and 48×48, excludes full-target training
duplicates in both arms, and holds the orientation fixed. The subject-disjoint
arm removes every training recipe of the test subject. It reports exact
nearest-oracle intersections/unions and training-only majority masks per
recipe, including the candidate counts. The seen and unseen training pools
have different sizes, so this is a transfer difficulty diagnostic rather than
an equal-budget model ablation. On the frozen 40 nonduplicate test recipes,
the same-view nearest-oracle mean drops from 0.996 to 0.781 at 24×24 and
0.988 to 0.785 at 48×48. The result survives the resolution change;
it is not a measured stroke-model accuracy.

Teacher-forced coordinate evaluation includes `coordinate_bin_argmax_ties`:
the mean minimum and maximum absolute bin error among maximal-logit bins,
the uniform tie-breaking expected MAE, and the tied-token fraction. Only
non-padding coordinate fields are included. These diagnostics leave the
decoder and nominal coordinate MAE unchanged; they do not infer calibrated
probabilities or real-world accuracy.

Teacher-forced evaluation also reports `coordinate_group_rmse`. Pooled
RMSE weights every active coordinate token equally, while balanced-scene
RMSE weights each nonempty scene equally by its mean squared coordinate
error. The worst scene includes its index and active token count, and
decoder-layer summaries retain support and RMSE separately. This makes
small or short high-error scenes visible even when token-rich examples
dominate the pooled score. Padded positions are excluded throughout;
the existing MAE and decoder are unchanged.
