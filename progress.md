# Progress

## Project
Convert the existing MDIGAN character model from missing-pose/direction generation into missing-frame walking-sequence generation.

## Current status
- Phase 1: complete
- Phase 2A: complete
- Next: validate Phase 2A experimentally, then decide Phase 2B

## Goal
Given only `frame0`, generate later walking frames.
Current supported target behavior:
- `frame0 -> frame1`
- `frame0 -> frame2`
using single-target prediction with temporal frames treated as domains.

## Dataset assumption
Dataset path:
`rpg-maker-2000/{train,test}/1-left`

Grouping assumption:
- every 3 consecutive images form one walking cycle for one character
- `(0,1,2)` = one character's frames
- repeated through train and test

## Completed phases

### Phase 1
Baseline 2-domain adaptation:
- domains: `frame0`, `frame1`
- input: `frame0`
- target: `frame1`

Changes:
- created `prepare_walking_data.py`
- updated `configuration.py`
- reused all core model/training code unchanged

### Phase 2A
Extended the same approach to 3 domains:
- `frame0`
- `frame1`
- `frame2`

Result:
- the current model can target domain `1` or domain `2`
- inference can be run with only `frame0` observed and zero-filled remaining domains

Files changed in Phase 2A:
- `prepare_walking_data.py`
  - extended `FRAME_DOMAINS` from:
    - `["0-frame0", "1-frame1"]`
    to:
    - `["0-frame0", "1-frame1", "2-frame2"]`

No other code changes were required because the rest of the pipeline is parameterized by `--domains`.

## Phase 2A validation summary

Status: analyzed, ready to run experiment

Recommendations:
- Preferred sampler: `--input-dropout conservative`
- Do not move to Phase 2B yet
- First run Phase 2A experiments and evaluate output quality

Why:
- `conservative` partially matches the inference condition where only `frame0` is visible
- `none` creates a train/inference mismatch because the model always sees 2 visible sources during training
- direct `0 -> 2` and recursive `0 -> 1 -> 2` should both be tested

Decision gate before Phase 2B:
- If at least 6/10 test characters produce recognizable and plausible outputs, proceed to Phase 2B
- Otherwise debug Phase 2A first

## Current train commands

Simple sampler:
```bash
python train.py --walking --domains frame0 frame1 frame2 --input-dropout none --steps 10000 --evaluate-steps 1000 --no-tran --lambda-l1 100 --lambda-ssim 10
