"""
Joint evaluation script for walking-left temporal prediction.

Task:
    observed inputs: frame0, frame2
    missing targets: frame1, frame3

Outputs:
    eval_output/<run_string>/joint_eval/
        images/          per-character PNG panels
        comparison.png   thesis comparison grid in fixed panel order
        metrics.csv      per-character metrics for frame1 and frame3

Usage:
        python evaluate_phase2a.py <run_string>
"""

import csv
import os
import sys

import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

from util.dataset_utils import load_image, denormalize

IMAGE_SIZE = 64
INPUT_CHANNELS = 4
OUTPUT_CHANNELS = 4

TEST_DIR = os.path.join("datasets", "walking-left", "test")
DOMAIN_FOLDERS = ["0-frame0", "1-frame1", "2-frame2", "3-frame3"]


def load_test_images():
    """Returns list of (frame0, frame2, frame1, frame3) RGBA tensors in [-1,1]."""
    frame0_dir = os.path.join(TEST_DIR, DOMAIN_FOLDERS[0])
    num_chars = len([f for f in os.listdir(frame0_dir) if f.endswith(".png")])
    characters = []
    for idx in range(num_chars):
        frame0 = load_image(os.path.join(TEST_DIR, DOMAIN_FOLDERS[0], f"{idx}.png"),
                            IMAGE_SIZE, INPUT_CHANNELS, OUTPUT_CHANNELS)
        frame1 = load_image(os.path.join(TEST_DIR, DOMAIN_FOLDERS[1], f"{idx}.png"),
                            IMAGE_SIZE, INPUT_CHANNELS, OUTPUT_CHANNELS)
        frame2 = load_image(os.path.join(TEST_DIR, DOMAIN_FOLDERS[2], f"{idx}.png"),
                            IMAGE_SIZE, INPUT_CHANNELS, OUTPUT_CHANNELS)
        frame3 = load_image(os.path.join(TEST_DIR, DOMAIN_FOLDERS[3], f"{idx}.png"),
                            IMAGE_SIZE, INPUT_CHANNELS, OUTPUT_CHANNELS)
        characters.append((frame0, frame2, frame1, frame3))
    return characters


def predict_joint(generator, frame0_rgb, frame2_rgb):
    """Returns predicted frame1 and frame3 as RGB tensors in [-1,1]."""
    source_input = tf.concat([frame0_rgb, frame2_rgb], axis=-1)
    tf.debugging.assert_equal(tf.shape(source_input)[-1], 6)
    output = generator(source_input[tf.newaxis, ...], training=False)[0]
    tf.debugging.assert_equal(tf.shape(output)[-1], 6)
    return output[..., :3], output[..., 3:6]


def to_uint8(image):
    """Converts [-1,1] image to uint8 [0,255]."""
    return tf.cast(tf.clip_by_value(denormalize(image), 0, 255), tf.uint8)


def save_png(image, path):
    """Saves a [-1,1] tensor as a PNG file."""
    encoded = tf.image.encode_png(to_uint8(image))
    tf.io.write_file(path, encoded)


def compute_metrics(generated, ground_truth):
    """Returns (l1, ssim, psnr) for a pair of [-1,1] images."""
    l1 = float(tf.reduce_mean(tf.abs(generated - ground_truth)))
    ssim = float(tf.image.ssim(generated[tf.newaxis] + 1.0,
                               ground_truth[tf.newaxis] + 1.0, 2.0))
    psnr = float(tf.image.psnr(generated[tf.newaxis] + 1.0,
                               ground_truth[tf.newaxis] + 1.0, 2.0))
    return l1, ssim, psnr


def to_display(image):
    """Converts [-1,1] to [0,1] for matplotlib."""
    return np.clip(image.numpy() * 0.5 + 0.5, 0, 1)


def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluate_phase2a.py <run_string>")
        print("Example: python evaluate_phase2a.py 20260307-161254")
        sys.exit(1)

    run_string = sys.argv[1]
    model_path = os.path.join("output", run_string, "saved-model")
    out_base = os.path.join("eval_output", run_string, "joint_eval")
    img_dir = os.path.join(out_base, "images")
    os.makedirs(img_dir, exist_ok=True)

    print(f"Loading generator from {model_path}...")
    generator = tf.keras.models.load_model(model_path)

    print("Loading test images...")
    characters = load_test_images()
    num_chars = len(characters)
    print(f"Found {num_chars} test characters.")

    rows = []
    all_results = []

    for i, (frame0, frame2, gt1, gt3) in enumerate(characters):
        frame0_rgb = frame0[..., :3]
        frame2_rgb = frame2[..., :3]
        gt1_rgb = gt1[..., :3]
        gt3_rgb = gt3[..., :3]

        pred1, pred3 = predict_joint(generator, frame0_rgb, frame2_rgb)

        l1_f1, ssim_f1, psnr_f1 = compute_metrics(pred1, gt1_rgb)
        l1_f3, ssim_f3, psnr_f3 = compute_metrics(pred3, gt3_rgb)

        rows.append({
            "char": i,
            "l1_frame1": f"{l1_f1:.6f}",
            "ssim_frame1": f"{ssim_f1:.6f}",
            "psnr_frame1": f"{psnr_f1:.6f}",
            "l1_frame3": f"{l1_f3:.6f}",
            "ssim_frame3": f"{ssim_f3:.6f}",
            "psnr_frame3": f"{psnr_f3:.6f}",
            "l1_avg": f"{((l1_f1 + l1_f3) / 2.0):.6f}",
            "ssim_avg": f"{((ssim_f1 + ssim_f3) / 2.0):.6f}",
            "psnr_avg": f"{((psnr_f1 + psnr_f3) / 2.0):.6f}",
        })

        all_results.append((frame0_rgb, frame2_rgb, gt1_rgb, pred1, gt3_rgb, pred3))

        save_png(frame0_rgb, os.path.join(img_dir, f"joint_char_{i:03d}_input_frame0.png"))
        save_png(frame2_rgb, os.path.join(img_dir, f"joint_char_{i:03d}_input_frame2.png"))
        save_png(gt1_rgb, os.path.join(img_dir, f"joint_char_{i:03d}_gt_frame1.png"))
        save_png(pred1, os.path.join(img_dir, f"joint_char_{i:03d}_pred_frame1.png"))
        save_png(gt3_rgb, os.path.join(img_dir, f"joint_char_{i:03d}_gt_frame3.png"))
        save_png(pred3, os.path.join(img_dir, f"joint_char_{i:03d}_pred_frame3.png"))

        print(
            f"  char {i:2d} | "
            f"f1 L1={l1_f1:.4f} SSIM={ssim_f1:.4f} PSNR={psnr_f1:.3f} | "
            f"f3 L1={l1_f3:.4f} SSIM={ssim_f3:.4f} PSNR={psnr_f3:.3f}"
        )

    # -----------------------------------------------------------------------
    # Write CSV
    # -----------------------------------------------------------------------
    csv_path = os.path.join(out_base, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Averages
    def avg(key):
        return np.mean([float(r[key]) for r in rows])

    print("\n--- Joint Averages ---")
    print(f"  frame1: L1={avg('l1_frame1'):.4f} SSIM={avg('ssim_frame1'):.4f} PSNR={avg('psnr_frame1'):.3f}")
    print(f"  frame3: L1={avg('l1_frame3'):.4f} SSIM={avg('ssim_frame3'):.4f} PSNR={avg('psnr_frame3'):.3f}")
    print(f"  average over frame1+frame3: L1={avg('l1_avg'):.4f} SSIM={avg('ssim_avg'):.4f} PSNR={avg('psnr_avg'):.3f}")

    col_titles = ["frame0", "frame2", "GT1", "Pred1", "GT3", "Pred3"]
    ncols = len(col_titles)
    fig, axes = plt.subplots(num_chars, ncols, figsize=(3 * ncols, 3 * num_chars))
    if num_chars == 1:
        axes = axes[np.newaxis, :]

    for i, (frame0_rgb, frame2_rgb, gt1_rgb, pred1, gt3_rgb, pred3) in enumerate(all_results):
        imgs = [frame0_rgb, frame2_rgb, gt1_rgb, pred1, gt3_rgb, pred3]
        for j, img in enumerate(imgs):
            axes[i, j].imshow(to_display(img))
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(col_titles[j], fontsize=10)

    fig.suptitle(f"Joint Evaluation 0,2->1,3 - run {run_string}", fontsize=14, y=1.0)
    fig.tight_layout()
    grid_path = os.path.join(out_base, "comparison.png")
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {grid_path}")
    print(f"Saved: {img_dir}/ ({num_chars * 6} images)")


if __name__ == "__main__":
    main()
