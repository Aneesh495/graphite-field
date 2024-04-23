# 12 Publish only verified preview builds

## Context

A command that passes in a source checkout can fail in an installed wheel.

## Decision

Build a wheel and acceptance bundle from the pushed tagged commit. Install outside the checkout, stage GitHub assets in a draft, verify their hosted hashes and publish a prerelease.

## Consequences

Preview distribution exposes measured coverage. Stable status remains gated by the open research and flagship requirements.
