# 04 Constrain hatch geometry with learned masks

## Context

Independently decoded positions can cross a learned subject silhouette or oscillate between line endpoints.

## Decision

Represent hatch strokes in a direction-aligned basis and clip decoded spans against predicted occupancy. Guide contour windows around the traced boundary and retain learned displacement.

## Consequences

Ruled hatch paths preserve the specified angle. Some marks are removed when a mask fails the occupancy threshold.
