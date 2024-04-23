# 06 Predictable graphite accumulation

## Context

A plain alpha layer fails to express paper tooth, smudging and eraser wear.

## Decision

Use a stable paper field, saturating pigment, a bounded blur and surface wear. Composite graphite in a linear color space. Keep an alpha renderer for comparisons.

## Consequences

Medium controls have distinct visible effects. The implementation is an approximation with a fixed tile halo.
