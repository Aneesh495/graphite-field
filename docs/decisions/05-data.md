# 05 Freeze synthetic groups before fitting

## Context

The preview ships original geometry and contains no paired artist material.

## Decision

Assign recipe, synthetic style and source groups before generating sampled scene contexts. Record a target digest and exclude exact cross-split duplicate targets from held-out evaluation.

## Consequences

The preview supports controlled synthetic tests. It provides no independent artist claims.
