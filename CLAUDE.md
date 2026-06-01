# Project summary

This project modifies the existing MDIGAN-based character generation repository.
The original repo predicts a missing sprite pose/direction from multiple directions.
The new goal is to predict missing frames from a walking action sequence.

# Current objective

Use only the dataset path:
rpg-maker-2000/train/1-left

Interpret frames as temporal sequence slots, not direction domains.

Initial prototype:
- Given 0.png, predict 1.png
- Then extend to predict 2.png
- Later support generating both 1.png and 2.png from 0.png

# Core constraints

- Do not rewrite the project from scratch
- Prefer minimal edits to the existing codebase
- Reuse existing training scripts, configs, model classes, and data pipeline if possible
- Preserve pixel-art sharpness
- Avoid over-engineering
- Before editing code, inspect the repo and produce a migration plan
- Implement only one phase at a time
- State assumptions clearly
- Show exact file-level changes before making them

# What to inspect first

Please identify:
- dataset loading files
- domain / pose indexing logic
- generator input/output format
- discriminator input format
- training loop
- inference code
- config files / CLI entry points

# Output format preference

For planning, answer in this structure:
1. Relevant files
2. Current repo behavior
3. Minimal-change adaptation plan
4. Exact files to edit
5. Risks / assumptions
6. Next implementation step

For coding:
- show patch plan first
- then implement
- then explain how to test
