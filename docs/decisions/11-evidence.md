# 11 Recompute registered outcomes

## Context

A matching hash can still cover a false metric or unauthorized changed pixels.

## Decision

Bind source and asset hashes, then reload checkpoints, regenerate drawings and compare independently derived protection masks, counters and validation metrics.

## Consequences

Verification costs a rerun of the bounded workloads. Timing observations remain descriptive and depend on the capture system.
