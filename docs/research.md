# Corpus and evidence

## Corpus

The preview uses original synthetic geometry, metadata and prompts under CC0-1.0. Dataset examples identify subject, recipe group, split, source object, orientation, annotation, permissions, mark tags and exact target content. The author field refers to synthetic style groups. The preview contains no user-owned references or human artist captures. Reference control consists of scene parameters and a content-addressed checkpoint.

Training uses variants 0 through 3, validation 4 and test 5 through 6. Scene parameters are sampled only after this split. The manifest detects shared source, template and style groups. Two exact cross-split target hashes are excluded from the held-out sample pool. Distinct recipe IDs can still share some visual features.

The attached brief refers to Quick, Draw!, SketchRNN and DDPM. Quick, Draw! is a candidate for broad stroke pretraining with attribution under its published license. It contains fast drawings, so a separate rights-cleared paired graphite corpus is needed for detail validation. The preview imports zero Quick, Draw! records and implements no diffusion model. [Quick, Draw! data release at pinned revision](https://github.com/googlecreativelab/quickdraw-dataset/tree/5fe6c0a910b3732bc3db7639d3c9e7c287617f2f) · [SketchRNN v4](https://arxiv.org/abs/1704.03477v4) · [DDPM v2](https://arxiv.org/abs/2006.11239v2) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)

## Training and interpretation

Three local transformer runs use seeds 11, 23 and 47. A simple causal predecessor decoder matches seed 11 and optimizer budget. The shared layout planner receives supervised mask, depth and density labels. The decoder receives the predicted mask pooled into a six-by-six grid. Teacher forcing trains quantized stroke coordinates and attributes and a stop logit. Free-running inference feeds back predictions. The finite-angle scalar for hatching gives the compositor a consistent family of ruled strokes.

The release reports mask IoU against a constant training mask, teacher-forced coordinate-bin error against marginal tokens, and end-event recall. Coordinates are in the decoder's own basis, which varies between contour and hatch layers. The selected seed was designated for the preview. The simple decoder can have better held-out likelihood even when the local transformer has lower coordinate error. Neither teacher-forced metric substitutes for free-running image quality.

## Evidence coverage

| Gate | Preview evidence | Open coverage |
| --- | --- | --- |
| G01 | 400 versioned synthetic canvas cases check saved redraw, independent range and order validation, pixel keep-out, snapshot undo and fresh tile determinism. | Human drawings and additional platform builds. |
| G02 | Three randomized synthetic training runs, a matched ablation, curves, weights and a grouped manifest. | Paired authorized detailed sketches, independent artists and high-detail training campaign. |
| G03 | 320 frozen prompts with 1 to 6 subjects, unusual placements, alternate shadow directions and 32 drawn text probes. Slot and parser checks, per-image tonal distance and line-turn statistics. | Blinded human adherence and detail scores. The product does not draw text. |
| G04 | Moonlit study with three fixed subjects, pixel-level diff, retained strokes, 2400 × 1920 PDF and editable replay. | Broader user studies. |
| G05 | Semantic negative controls for leakage, foreign checkpoint data, pressure, bogus stroke detail and claimed pixel counts. Per-prompt inference timing, paired demo raster time and peak process RSS. | Production hardware breadth and larger real-data integrity audit. |

Time to the first usable stroke is the time until the generated drawing returns with editable strokes. This implementation returns the drawing as one result. Tonal histogram distance compares the learned and procedural previews at fixed resolution. Cast-shadow angle is measured from explicit geometric cast marks, which are not a learned output. A/B assignment and rating templates ship with the evidence bundle. Give reviewers the appropriate pair images and prompt IDs without the assignment file.

The same-stroke renderer control records four in-process cold-tile measurements per medium, alternating the order. Compare `demo/before.png` and `demo/alpha-control.png` for the medium effect. Both modes use the same dimensions, drawing and original stroke IDs.

The verifier reads the captured inputs again and recomputes acceptance results. It checks the expected source SHA string and installed source map. GitHub's returned tag object and independently checked asset hashes bind the released build to the repository. Tensor library and CPU differences may affect exact free-running replay. Verify on the capture environment if cross-platform replay diverges.
