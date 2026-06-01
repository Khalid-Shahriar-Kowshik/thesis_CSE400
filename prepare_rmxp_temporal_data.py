"""
Prepares a 3-domain temporal dataset for RPG Maker XP from the left-walking strip.

Source: datasets/rpg-maker-xp/{train,test}/1-left/
Target: datasets/rpg-maker-xp/{train,test}/{0-frame0,1-frame1,2-frame2}/

Assumption: files are ordered in contiguous groups of 3 walking frames per character.

Run once before training in 3-frame mode:
    python prepare_rmxp_temporal_data.py
"""

import os
import shutil

FRAMES_PER_CHARACTER = 3
SOURCE_DATASET = os.path.join("datasets", "rpg-maker-xp")
SOURCE_DIRECTION = "1-left"
FRAME_DOMAINS = ["0-frame0", "1-frame1", "2-frame2"]


def _sorted_png_files(path):
    return sorted(
        [f for f in os.listdir(path) if f.endswith(".png")],
        key=lambda x: int(x.split(".")[0]),
    )


def _reset_target_dirs(base_split_dir):
    for domain in FRAME_DOMAINS:
        target_dir = os.path.join(base_split_dir, domain)
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(target_dir, exist_ok=True)


def _copy_grouped_frames(source_dir, split):
    source_files = _sorted_png_files(source_dir)
    full_character_count = len(source_files) // FRAMES_PER_CHARACTER
    used_files = full_character_count * FRAMES_PER_CHARACTER
    remainder = len(source_files) - used_files
    if remainder > 0:
        print(
            f"{split}: warning - {remainder} leftover source files do not complete a 3-frame character and will be ignored"
        )

    num_characters = full_character_count
    split_dir = os.path.join(SOURCE_DATASET, split)
    _reset_target_dirs(split_dir)

    for char_idx in range(num_characters):
        for frame_idx, domain in enumerate(FRAME_DOMAINS):
            src_index = (char_idx * FRAMES_PER_CHARACTER) + frame_idx
            src = os.path.join(source_dir, source_files[src_index])
            dst = os.path.join(split_dir, domain, f"{char_idx}.png")
            shutil.copy2(src, dst)

    print(f"{split}: {used_files}/{len(source_files)} source images used -> {num_characters} temporal characters")


for split_name in ["train", "test"]:
    split_source = os.path.join(SOURCE_DATASET, split_name, SOURCE_DIRECTION)
    if not os.path.isdir(split_source):
        raise FileNotFoundError(f"Missing source folder: {split_source}")
    _copy_grouped_frames(split_source, split_name)

train_total = len(os.listdir(os.path.join(SOURCE_DATASET, "train", FRAME_DOMAINS[0])))
test_total = len(os.listdir(os.path.join(SOURCE_DATASET, "test", FRAME_DOMAINS[0])))
print(f"\nDone. Total temporal characters: {train_total + test_total} (train={train_total}, test={test_total})")
