# Corpus and evidence

## Corpus

The preview uses original synthetic geometry, metadata and prompts under CC0-1.0. Dataset examples identify subject, recipe group, split, source object, orientation, annotation, permissions, mark tags and exact target content. The author field refers to synthetic style groups. The preview contains no user-owned references or human artist captures. Reference control consists of scene parameters and a content-addressed checkpoint.

Training uses variants 0 through 3, validation 4 and test 5 through 6. Scene parameters are sampled only after this split. The manifest detects shared source, template and style groups. Two exact cross-split target hashes are excluded from the held-out sample pool. Distinct recipe IDs can still share some visual features.

The pretraining experiment uses 512 simplified Quick, Draw! drawings across eight categories, from Google, Inc. and Quick, Draw! contributors under CC BY 4.0. The frozen slice uses recognized, deduplicated drawings. It retains ordered XY strokes and the category, and removes the original timestamp, country and key ID. The experiment does not use the slice for graphite supervision or validation. Fast drawings still leave paired high-detail graphite and artist-held-out evaluation open. [Quick, Draw! data release at pinned revision](https://github.com/googlecreativelab/quickdraw-dataset/tree/5fe6c0a910b3732bc3db7639d3c9e7c287617f2f) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [SketchRNN v4](https://arxiv.org/abs/1704.03477v4) · [DDPM v2](https://arxiv.org/abs/2006.11239v2) · [Synthetic corpus CC0](https://creativecommons.org/publicdomain/zero/1.0/)

The [slice manifest](../graphite_field/quickdraw-manifest.json) records each Google Cloud object generation, compressed package contents are fixed in the wheel, and the verification bundle copies the same manifest and data. Run `python scripts/freeze_quickdraw.py graphite_field --verify` after installing the project to re-fetch the eight bounded prefixes and check the selection against the pinned upstream objects.

## Training and interpretation

Three local transformer runs use seeds 11, 23 and 47. A simple causal predecessor decoder matches seed 11 and optimizer budget. The shared layout planner receives supervised mask, depth and density labels. The decoder receives the predicted mask pooled into a six-by-six grid. Teacher forcing trains quantized stroke coordinates and attributes and a stop logit. Free-running inference feeds back predictions. The finite-angle scalar for hatching gives the compositor a consistent family of ruled strokes.

The transfer run initializes identically to scratch seed 11 and adds 256 decoder-only updates from Quick, Draw! before starting the same synthetic fitting budget. Those updates predict coordinates, lifts and stop events. The source omits pressure, tilt and width, so the pretraining loss excludes those fields. The preview continues to use the from-scratch seed 47. The transfer comparison includes extra optimizer steps and does not isolate their effect from the source data.

The release reports mask IoU against a constant training mask, teacher-forced coordinate-bin error against marginal tokens, and end-event recall. Coordinates are in the decoder's own basis, which varies between contour and hatch layers. The selected seed was designated for the preview. The simple decoder can have better held-out likelihood even when the local transformer has lower coordinate error. Neither teacher-forced metric substitutes for free-running image quality.

## Evidence coverage

| Gate | Preview evidence | Open coverage |
| --- | --- | --- |
| G01 | 400 versioned synthetic canvas cases check saved redraw, independent range and order validation, pixel keep-out, snapshot undo and fresh tile determinism. | Human drawings and additional platform builds. |
| G02 | Three randomized synthetic runs, a matched decoder ablation, one attributed stroke-transfer run, curves, weights and grouped manifests. | Paired authorized detailed sketches, independent artists and high-detail training campaign. |
| G03 | 320 frozen prompts with 1 to 6 subjects, varied positions and shadows, and 32 editable sign checks that verify glyph strokes and visible raster contribution. | Blinded human adherence and detail scores. Signs support one short uppercase line. |
| G04 | Moonlit study with three fixed subjects, pixel-level diff, retained strokes, 2400 × 1920 PDF and editable replay. | Broader user studies. |
| G05 | Semantic negative controls for leakage, foreign checkpoint data, pressure, bogus stroke detail and claimed pixel counts. Per-prompt inference timing, paired demo raster time and peak process RSS. | Production hardware breadth and larger real-data integrity audit. |

Time to the first usable stroke is the time until the generated drawing returns with editable strokes. This implementation returns the drawing as one result. Tonal histogram distance compares the learned and procedural previews at fixed resolution. Cast-shadow angle is measured from explicit geometric cast marks, which are not a learned output. A/B assignment and rating templates ship with the evidence bundle. Give reviewers the appropriate pair images and prompt IDs without the assignment file.

The same-stroke renderer control records four in-process cold-tile measurements per medium, alternating the order. Compare `demo/before.png` and `demo/alpha-control.png` for the medium effect. Both modes use the same dimensions, drawing and original stroke IDs.

The strict verifier recomputes acceptance from captured inputs, including the pretraining stage and held-out metrics. It checks the source SHA and installed source map. GitHub's returned tag object and the checked asset digests bind the released build to the repository. Tensor library and CPU differences can affect exact free-running replay. On another platform, `verify --portable-demo` checks the evidence asset inventory, retained strokes, protected pixels and print dimensions, and reports observed drift instead of certifying exact replay.

### Phase-sensitive texture checks

The radial spectrum comparison intentionally ignores spatial phase.
For equal-sized grayscale arrays, `graphite_field.texture.periodic_texture_registration`
reports normalized correlation at zero offset and the maximum over
all circular shifts. Valid unique offsets are row/column shifts applied
to the candidate; ambiguous peaks are counted and have no reported
single offset. Constant arrays have no defined correlation. A matching
texture spectrum therefore should not be interpreted as spatial
fidelity. Periodic registration is a diagnostic, not an instruction
to move an image or a substitute for blind artist judgments.

### Nonperiodic registration support

`linear_texture_registration(reference, candidate, max_shift=(dy, dx),
min_overlap=.5)` restricts the search to finite overlapping pixels; no
wraparound is allowed. Each candidate requires at least three pixels and
the specified support fraction. A unique peak reports its offset and
paired pixel count, ties report no single offset, and constant overlaps
are excluded. In 120 seeded independent 12×12 Gaussian field pairs,
unrestricted searches allowing two-pixel overlaps all attained Pearson
correlation 1; the median maximum with at least 72 pixels was 0.258.
All 120 deliberately shifted, noiseless controls were recovered under
that support constraint. This demonstrates the small-overlap problem,
not a universal threshold or a real-image accuracy claim.

### Signed contrast response (synthetic diagnostic)

`texture_contrast_response(reference, candidate)` fits brightness-independent
signed contrast gain and reports unexplained RMS relative to reference
texture. Contrast inversion can have a tiny raw relative image error under
a large shared baseline; gain below zero is evidence of inversion in this
linear descriptive fit, not semantic fidelity. A constant reference returns
null for gain and residual ratio. Registration is a separate operation.

A fixed-seed 400-case synthetic inversion experiment (baseline 20–100,
gain −1.5 to −0.5, Gaussian noise SD 0.05) found 391 cases with raw relative
L2 below 0.1 but fluctuation-relative L2 above one. All 400 fitted gains were
negative. Independent least-squares comparison agreed within 1.3e-14.
