# Phase 2A Task

## Context
Phase 1 is already working.

Current Phase 1 behavior:
- input: `frame0`
- target: `frame1`
- domains: `frame0`, `frame1`

The project is a modified version of the existing MDIGAN repository.
We are reusing the current architecture and treating temporal walking frames as domains.

## Goal
Extend the current setup from 2 domains to 3 domains:

- `frame0`
- `frame1`
- `frame2`

New target behavior:
- given only `frame0`, the model should be able to predict either:
  - `frame1`, or
  - `frame2`

Important:
This is still **single-target prediction**.
Do NOT try to generate both `frame1` and `frame2` in one forward pass yet.

## Constraints
- Do not redesign the architecture yet
- Keep the existing MDIGAN formulation
- Treat temporal frames as domains
- Implement the smallest possible change
- Reuse the existing data flow, sampler, training loop, and inference path if possible
- Prefer local edits over refactoring
- Preserve pixel-art sharpness
- State assumptions clearly

## Required work
1. Update dataset preparation to include `frame2`
2. Update configuration so the model can train with 3 domains
3. Verify whether current sampling logic works when only `frame0` is observed
4. Verify whether target-domain selection supports both target `1` and target `2`
5. Verify whether evaluation/export/inference still works with 3 domains
6. Implement only the minimal code changes needed for Phase 2A

## First step
Before writing code:
- inspect the current Phase 1 implementation
- identify exact files that must change
- identify files that should remain unchanged
- show a short patch plan

## Deliverables after implementation
Please provide:

1. Files changed
2. What changed in each file
3. Updated train command
4. Inference example for target domain `1` (`frame1`)
5. Inference example for target domain `2` (`frame2`)
6. Assumptions / limitations

## Non-goals
Do NOT do these in this phase:
- do not generate both `frame1` and `frame2` in one pass
- do not add a temporal discriminator
- do not redesign the generator
- do not introduce a new architecture unless absolutely necessary

## Preferred result
The preferred Phase 2A result is:
- dataset contains `frame0`, `frame1`, `frame2`
- training uses 3 domains
- at inference, I can pass:
  - target domain `1` to generate `frame1`
  - target domain `2` to generate `frame2`

## Final instruction
Show the patch plan first.
Wait for approval if the required changes are larger than expected.
Otherwise implement Phase 2A only.
