# 02 Per-subject learned occupancy

## Context

A whole-frame mask would fuse adjacent subjects at small resolution and lose stable edit slots.

## Decision

Keep user positions as immutable slot centers. Predict local occupancy, depth and density with shared learned layers, then pool occupancy for the stroke decoder.

## Consequences

Placement precision belongs to the grammar and plan quality belongs to the learned silhouettes. Depth orders strokes within each visual layer.
