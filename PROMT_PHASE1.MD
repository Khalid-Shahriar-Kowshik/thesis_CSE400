You are an expert ML research engineer working inside an existing GAN codebase.

Task:
Modify this repository so it no longer predicts a missing pose from [front, back, left, right].
Instead, it must predict missing frames from a walking action sequence.

Dataset restriction:
Use only:
rpg-maker-2000/train/1-left

New interpretation:
- frame 0, frame 1, frame 2, ... are temporal slots
- not pose directions

Initial training objective:
- given 0.png, generate 1.png
- then adapt to generate 2.png
- after that, evaluate how to generate 1.png and 2.png together

Important:
- Do NOT rewrite the project from scratch
- Prefer minimal changes
- Reuse existing architecture where possible
- First inspect the codebase and find the files responsible for:
  - dataset loading
  - domain definitions
  - generator inputs and outputs
  - discriminator logic
  - training loop
  - inference flow
  - configs

Before coding, produce:
A. Relevant file map
B. Current architecture summary
C. Minimal-change migration strategy
D. Exact files to edit
E. Proposed tensor/input-output changes
F. Testing plan
G. Risks and assumptions

Then stop and wait for approval.

When planning, prioritize:
1. Fastest path to a working baseline
2. Compatibility with current code
3. Simplicity over ideal redesign
4. A thesis-friendly design that can later be extended
