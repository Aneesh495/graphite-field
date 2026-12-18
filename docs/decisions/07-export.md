# 07 Print raster and vector centerlines

## Context

Smudge and paper grain cannot be transferred faithfully as individual SVG paths.

## Decision

Export PNG and raster-backed PDF for complete appearance, original construction and contour geometry for SVG, and editable JSON for full state.

## Consequences

Print dimensions follow DPI. Editing protected patches requires the JSON drawing or snapshot history.
