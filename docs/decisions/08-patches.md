# 08 Store each region as a clipped patch

## Context

Rewriting the global stroke list risks changing pixels beyond an edited region across brush and smudge boundaries.

## Decision

Render a replacement candidate per tile and copy pixels only inside the edit rectangle minus protected rectangles. Preserve original strokes and apply patches in recorded order.

## Consequences

Pinned pixels stay reproducible at each resolution. Each patch adds bounded history and rendering cost.
