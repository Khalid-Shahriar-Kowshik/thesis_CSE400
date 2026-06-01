# Run Phase 2A Experiment

## Context
Phase 2A implementation is complete.
Validation analysis recommends using the conservative sampler.

## Goal
Run and support the Phase 2A experiment for these cases:
- direct `frame0 -> frame1`
- direct `frame0 -> frame2`
- recursive `frame0 -> frame1 -> frame2`

## Task
Do not redesign the architecture.

Help me with the minimum code or script support needed to:
1. run training with the recommended settings
2. generate direct predictions for target domain 1 and 2
3. generate recursive predictions for frame2 using generated frame1
4. save outputs in a thesis-friendly format
5. compute basic metrics:
   - L1
   - SSIM

## Deliverables
Please provide:
1. exact training command
2. exact inference workflow
3. evaluation script plan
4. output folder structure
5. minimal code changes required
6. what figures/tables I should save for the thesis

## Constraints
- keep changes minimal
- reuse the current saved model and inference path if possible
- no architecture changes yet
- prioritize reproducible evaluation
