# 09 Persist immutable local snapshots

## Context

A process crash or concurrent request can corrupt a mutable drawing file or overwrite a prior edit.

## Decision

Content-address a snapshot by version, drawing, action and parent. Complete writes drive lineage and repeat operations converge to the same snapshot.

## Consequences

Restart is straightforward and history can branch. The browser remembers its active ID, while the store enforces a bounded write budget.
