# Operator runbook

## Start and recover

Run the editor with `graphite serve --store runs/studio --port 8711`. Learned edit operations need the matching `--checkpoint`. The server binds to loopback. Open a specific store again after a restart. The browser keeps the last opened snapshot ID locally. The immutable snapshot files contain drawing, parent and action. Use Print and Editable drawing to transfer a copy between stores.

A request that fails input validation returns an error code and leaves the parent snapshot intact. If an interrupted write leaves a temporary dot-file, the next read uses the last complete named snapshot. Identical operations produce the same snapshot identity. Undo and redo move the browser pointer between snapshots. Ordinary edits retain earlier branches.

The drawing contract is version 1. It stores normalized points, unique stroke IDs, stable layer and replay order, pressure between zero and one, tilt between negative and positive one, and normalized width. Canvas masks are normalized rectangles. Pixel bounds expand outward to integer boundaries. Protect masks win over the edit region, and later patches win over earlier patches in their own eligible pixels.

## Resource limits

The server accepts at most two active expensive requests, runs one generator at a time, and bounds input JSON at 12 MB, the immutable store at 384 MB and memory for cached tiles by tile count. Keep the renderer under 8.4 megapixels. Use separate directories for repeated campaigns so previous evidence remains intact. The temporary 400-canvas snapshot workload is cleaned after capture. Preview packaging requires a wheel and an already verified evidence directory.

If the browser returns a busy message, let the earlier export finish and retry. If the drawing approaches its patch limit, save it and create a new base drawing. If checkpoint load fails, verify its hash, install PyTorch and select the checkpoint associated with the drawing. The reference engine remains available through new generation.

## Verify a release

```sh
graphite_tag="$(gh release list --repo Aneesh495/graphite-field --exclude-drafts --limit 1 --json tagName --jq '.[0].tagName')"
gh release download "$graphite_tag" --repo Aneesh495/graphite-field --dir preview
cd preview
shasum -a 256 -c SHA256SUMS
python -m zipfile -e graphite-field-evidence.zip evidence
graphite verify evidence --source "$(python -c 'import json; print(json.load(open("verification-summary.json"))["source"])')"
```

The complete verification requires the release's installed wheel and PyTorch. Inspect `demo/demo.json`, `performance.json`, `training/*.json` and `prompt-results.json` for the observed results. The hosted verification log is linked from the release.

For a different CPU or operating system, run the same command with `--portable-demo`. This checks the packaged hashes and recomputes the moonlit edit's protection and print invariants. The result reports raster drift and exact-mark equality. Use the strict command on the capture platform for the full training and prompt replay.
