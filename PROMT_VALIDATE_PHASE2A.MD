# Evaluation 2A Task

## Context
Phase 2A is implemented and initial results are good.

Current measured results:
- Direct `0 -> 1`: L1 = 0.0317, SSIM = 0.8884
- Direct `0 -> 2`: L1 = 0.0491, SSIM = 0.8437
- Recursive `0 -> 1 -> 2`: L1 = 0.0530, SSIM = 0.8311

The base repository and evaluation style are inspired by:
"A Missing Data Imputation GAN for Character Sprite Generation"

However, our task is not identical:
- original paper: generate one missing pose from up to 3 available poses
- our task: generate future walking-frame images from a single observed frame, with temporal frames treated as domains

## Goal
Create a stronger and thesis-ready Evaluation 2A before Phase 2B.

## Requirements
I want an adapted evaluation plan and implementation support that compares my model to the original paper's evaluation style where appropriate, while also adding metrics that better fit pixel-art frame prediction.

## Specific tasks
1. Design an evaluation protocol that adapts the paper's Tables 3, 4, and 5 to my temporal frame-generation setting
2. Clearly state which comparisons are directly comparable and which are only adapted analogues
3. Propose exact table formats I should report in the thesis
4. Implement or plan metrics for:
   - FID
   - KID
   - L1
   - SSIM
   - PSNR
   - palette consistency
   - edge sharpness
   - optional tile/grid consistency
5. Recommend how to organize one-source vs two-source experiments for my dataset
6. Recommend how to compare:
   - direct `0 -> 2`
   - recursive `0 -> 1 -> 2`
7. Recommend whether I should also run ablations for:
   - input dropout strategy
   - capacity
   - forward replacer / cycle variant
8. Produce a practical implementation plan with minimal code changes

## Deliverables
Please provide:
1. a thesis-ready evaluation design
2. exact proposed tables
3. exact metrics to compute
4. which experiments need to be run
5. which can reuse existing outputs
6. a patch plan for evaluation scripts
7. a discussion outline for writing this section in the thesis

## Constraints
- Do not move to Phase 2B yet
- Focus only on evaluation
- Keep the plan realistic for a small dataset and modest hardware
- Be explicit about limitations of FID on pixel art
