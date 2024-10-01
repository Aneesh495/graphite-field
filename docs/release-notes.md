Graphite Field preview ships a local pencil editor, a Python CLI, the selected synthetic checkpoint and the complete machine evidence bundle.

- Edit layered strokes, apply a protected region redraw, erase, undo, replay and export a print PDF.
- Reproduce 400 render and undo cases and 320 frozen prompts, including 32 editable lettering checks.
- Compare three from-scratch transformer runs, a simple decoder ablation and a 512-drawing Quick, Draw! transfer experiment.
- Audit the downloaded demo on another platform with `graphite verify --portable-demo` and see the exact raster and learned-mark drift.
- The moonlit study includes the original and edited stroke documents, pixel-difference mask and 300 DPI PDF.
- Install the wheel with Python 3.12. Install PyTorch 2.8.0 separately for learned generation, then pass the supplied checkpoint to `graphite serve --checkpoint graphite-field-local-47.pt`.

The shipped checkpoint uses original synthetic recipes. Artist-held-out validation, paired high-detail drawings and blinded human ratings remain open. Release coverage is recorded in the verification summary. Source ownership and history targets for the flagship remain open.
