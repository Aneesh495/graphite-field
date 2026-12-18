# 10 Share the editor and CLI operator

## Context

A browser-specific model would require two rendering and editing implementations.

## Decision

Run a loopback HTTP service around generation, rendering and snapshot storage. Bound payload size and concurrent work. Keep the browser responsible for pointer interaction and views.

## Consequences

The browser and CLI share drawing invariants. Network collaboration and remote hosting are outside the preview.
