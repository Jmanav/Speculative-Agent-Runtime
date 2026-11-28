# 0004: Phase 1 development and benchmark hardware

- **Status:** accepted
- **Date:** 2026-11-22
- **Phase:** 1

## Context

The compute plan treats the shared H100 as optional. Phase 1 verification item 8 requires H100 results. Development can proceed locally and on Kaggle while access to the H100 is intermittent.

## Decision

Develop the client and run offline tests locally. Use one Kaggle T4 for live development and probe `Qwen/Qwen3-4B-Instruct-2507` first. Select the model and parser in ADR 0003 after observing the probe and task smoke results. Revalidate the selected configuration on the borrowed H100 for the official Phase 1 campaign.

## Alternatives

The compute plan permits another matched GPU type for a comparison. This would make scheduling easier but would leave the explicit H100 verification item open.

## Consequences

Label T4 observations as exploratory. Official completion requires archived H100 results across at least three latency profiles and three repeats. If hardware access is delayed after implementation, record the official benchmark as pending.
