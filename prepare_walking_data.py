"""
Prepares a 4-domain (frame0, frame1, frame2, frame3) walking dataset from rpg-maker-2000/1-left.

Assumption: each direction folder stores 4 walking frames per character in
sequence (0,1,2,3 = char 0; 4,5,6,7 = char 1; ...). This script copies all 4
frames of each character into separate domain folders so the existing
multi-domain data loader can consume them unchanged.

Source: datasets/rpg-maker-2000/{train,test}/1-left/
Target: datasets/walking-left/{train,test}/{0-frame0,1-frame1,2-frame2,3-frame3}/

Run once before training:
    python prepare_walking_data.py
"""

import os
import shutil

FRAMES_PER_CHARACTER = 4
SOURCE_DATASET = os.path.join("datasets", "rpg-maker-2000")
TARGET_DATASET = os.path.join("datasets", "walking-left")
SOURCE_DIRECTION = "1-left"
FRAME_DOMAINS = ["0-frame0", "1-frame1", "2-frame2", "3-frame3"]  # frame indices 0, 1, 2 and 3

for split in ["train", "test"]:
    source_dir = os.path.join(SOURCE_DATASET, split, SOURCE_DIRECTION)
    source_files = sorted(
        [f for f in os.listdir(source_dir) if f.endswith(".png")],
        key=lambda x: int(x.split(".")[0]),
    )
    if len(source_files) % FRAMES_PER_CHARACTER != 0:
        raise ValueError(
            f"{split}: expected a multiple of {FRAMES_PER_CHARACTER} files in {source_dir}, "
            f"found {len(source_files)}"
        )
    num_characters = len(source_files) // FRAMES_PER_CHARACTER

    # create target directories
    for domain in FRAME_DOMAINS:
        target_dir = os.path.join(TARGET_DATASET, split, domain)
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(target_dir, exist_ok=True)

    # copy frame 0 and frame 1 for each character
    for char_idx in range(num_characters):
        for frame_idx, domain in enumerate(FRAME_DOMAINS):
            src = os.path.join(source_dir, source_files[char_idx * FRAMES_PER_CHARACTER + frame_idx])
            dst = os.path.join(TARGET_DATASET, split, domain, f"{char_idx}.png")
            shutil.copy2(src, dst)

    print(f"{split}: {len(source_files)} source images -> {num_characters} characters")

train_total = len(os.listdir(os.path.join(TARGET_DATASET, "train", FRAME_DOMAINS[0])))
test_total = len(os.listdir(os.path.join(TARGET_DATASET, "test", FRAME_DOMAINS[0])))
total = train_total + test_total
print(f"\nDone. Total characters: {total} (train={train_total}, test={test_total})")
print("Set dataset_sizes entry for walking-left to 54 in configuration.py")
