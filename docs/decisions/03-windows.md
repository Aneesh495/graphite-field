# 03 Quantized local stroke windows

## Context

Whole-drawing token sequences would duplicate scene context and increase training cost.

## Decision

Use five-point local windows, quantized pressure, tilt, width and lift, plus a stop event. A short causal attention band reads prior local windows. Fit a matched simple predecessor decoder.

## Consequences

Training fits on the CPU. Teacher-forced likelihood and free-running quality can disagree.
