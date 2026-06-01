"""
Joint full evaluation script for walking-left temporal prediction.

Task:
    observed inputs: frame0, frame2
    missing targets: frame1, frame3

Metrics:
    L1, SSIM, PSNR, palette size delta, color histogram distance
Computed separately for frame1 and frame3, plus averaged summary.

Usage:
        python evaluate_phase2a_full.py <run_string>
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


# ===========================================================================
# Image helpers
# ===========================================================================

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
    source_input = tf.concat([frame0_rgb, frame2_rgb], axis=-1)
    tf.debugging.assert_equal(tf.shape(source_input)[-1], 6)
    output = generator(source_input[tf.newaxis, ...], training=False)[0]
    tf.debugging.assert_equal(tf.shape(output)[-1], 6)
    return output[..., :3], output[..., 3:6]


def to_uint8_np(image):
    """[-1,1] tensor → uint8 numpy [0,255]."""
    arr = denormalize(image).numpy()
    return np.clip(arr, 0, 255).astype(np.uint8)


def save_png(image, path):
    encoded = tf.image.encode_png(
        tf.cast(tf.clip_by_value(denormalize(image), 0, 255), tf.uint8))
    tf.io.write_file(path, encoded)


def to_display(image):
    return np.clip(image.numpy() * 0.5 + 0.5, 0, 1)


def metric_l1(gen, gt):
    return float(tf.reduce_mean(tf.abs(gen - gt)))


def metric_ssim(gen, gt):
    return float(tf.image.ssim(gen[tf.newaxis] + 1.0, gt[tf.newaxis] + 1.0, 2.0))


def metric_psnr(gen, gt):
    return float(tf.image.psnr(gen[tf.newaxis] + 1.0, gt[tf.newaxis] + 1.0, 2.0))


def metric_palette_delta(gen, gt):
    """Difference in number of unique RGBA colours."""
    gen_u8 = to_uint8_np(gen).reshape(-1, 4)
    gt_u8 = to_uint8_np(gt).reshape(-1, 4)
    gen_colors = len(set(map(tuple, gen_u8)))
    gt_colors = len(set(map(tuple, gt_u8)))
    return gen_colors - gt_colors  # positive = generated has MORE colours (blurring)


def metric_color_histogram_distance(gen, gt):
    """Histogram cumulative-distance between RGB channels."""
    gen_u8 = to_uint8_np(gen)[..., :3].reshape(-1, 3)
    gt_u8 = to_uint8_np(gt)[..., :3].reshape(-1, 3)
    dist = 0.0
    for ch in range(3):
        h_gen, _ = np.histogram(gen_u8[:, ch], bins=256, range=(0, 255), density=True)
        h_gt, _ = np.histogram(gt_u8[:, ch], bins=256, range=(0, 255), density=True)
        dist += float(np.sum(np.abs(np.cumsum(h_gen) - np.cumsum(h_gt))))
    return dist / 3.0

def compute_all_metrics(gen, gt):
    return {
        "l1":        metric_l1(gen, gt),
        "ssim":      metric_ssim(gen, gt),
        "psnr":      metric_psnr(gen, gt),
        "palette_d": metric_palette_delta(gen, gt),
        "hist_dist": metric_color_histogram_distance(gen, gt),
    }
def run_joint_inference(generator, characters):
    results = []
    for i, (frame0, frame2, gt1, gt3) in enumerate(characters):
        frame0_rgb = frame0[..., :3]
        frame2_rgb = frame2[..., :3]
        gt1_rgb = gt1[..., :3]
        gt3_rgb = gt3[..., :3]

        pred1, pred3 = predict_joint(generator, frame0_rgb, frame2_rgb)

        result = {
            "idx": i,
            "frame0": frame0_rgb,
            "frame2": frame2_rgb,
            "gt1": gt1_rgb,
            "gt3": gt3_rgb,
            "pred1": pred1,
            "pred3": pred3,
            "frame1": compute_all_metrics(pred1, gt1_rgb),
            "frame3": compute_all_metrics(pred3, gt3_rgb),
        }

        result["avg"] = {
            key: (result["frame1"][key] + result["frame3"][key]) / 2.0
            for key in result["frame1"].keys()
        }
        results.append(result)
        print(f"  char {i:2d} done")

    return results


# ===========================================================================
# Table formatters
# ===========================================================================

def avg_metric(results, branch, metric_key):
    vals = [r[branch][metric_key] for r in results]
    return np.mean(vals), np.std(vals)


def print_table(title, headers, rows_data):
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}")
    header_line = " | ".join(f"{h:>14s}" for h in headers)
    print(f"  {header_line}")
    print(f"  {'-' * len(header_line)}")
    for row in rows_data:
        row_line = " | ".join(f"{c:>14s}" for c in row)
        print(f"  {row_line}")


def fmt(mean, std=None):
    if std is not None:
        return f"{mean:.4f}±{std:.4f}"
    return f"{mean:.4f}"


def generate_tables(results):
    headers = ["Target", "L1", "SSIM", "PSNR", "Palette Δ", "Hist Dist"]
    rows = []
    for branch, label in [("frame1", "Frame1"), ("frame3", "Frame3"), ("avg", "Average")]:
        m_l1, _ = avg_metric(results, branch, "l1")
        m_ssim, _ = avg_metric(results, branch, "ssim")
        m_psnr, _ = avg_metric(results, branch, "psnr")
        m_pal, _ = avg_metric(results, branch, "palette_d")
        m_hist, _ = avg_metric(results, branch, "hist_dist")
        rows.append([label, fmt(m_l1), fmt(m_ssim), fmt(m_psnr), fmt(m_pal), fmt(m_hist)])
    print_table("Table 1 - Joint Task Summary (0,2 -> 1,3)", headers, rows)

    headers = ["Char", "F1 L1", "F1 SSIM", "F3 L1", "F3 SSIM", "AVG L1", "AVG SSIM"]
    rows = []
    for r in results:
        rows.append([
            str(r["idx"]),
            fmt(r["frame1"]["l1"]),
            fmt(r["frame1"]["ssim"]),
            fmt(r["frame3"]["l1"]),
            fmt(r["frame3"]["ssim"]),
            fmt(r["avg"]["l1"]),
            fmt(r["avg"]["ssim"]),
        ])
    print_table("Table 2 - Per-Character Joint Breakdown", headers, rows)


# ===========================================================================
# CSV export
# ===========================================================================

def write_csvs(results, out_base):
    branches = ["frame1", "frame3", "avg"]
    metric_keys = ["l1", "ssim", "psnr", "palette_d", "hist_dist"]

    # full per-character CSV
    csv_path = os.path.join(out_base, "metrics_full.csv")
    with open(csv_path, "w", newline="") as f:
        fields = ["char"]
        for branch in branches:
            for mk in metric_keys:
                fields.append(f"{branch}_{mk}")
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            row = {"char": r["idx"]}
            for branch in branches:
                for mk in metric_keys:
                    row[f"{branch}_{mk}"] = f"{r[branch][mk]:.6f}"
            writer.writerow(row)
    print(f"Saved: {csv_path}")

    # summary CSV (averages)
    summary_path = os.path.join(out_base, "metrics_summary.csv")
    with open(summary_path, "w", newline="") as f:
        fields = ["target"] + metric_keys
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for branch in branches:
            row = {"target": branch}
            for mk in metric_keys:
                vals = [r[branch][mk] for r in results]
                row[mk] = f"{np.mean(vals):.6f}"
            writer.writerow(row)
    print(f"Saved: {summary_path}")


# ===========================================================================
# Figures
# ===========================================================================

def save_comparison_grid(results, out_base, run_string):
    """Main thesis figure with fixed panel order."""
    num_chars = len(results)
    col_titles = ["frame0", "frame2", "GT1", "Pred1", "GT3", "Pred3"]
    ncols = len(col_titles)
    fig, axes = plt.subplots(num_chars, ncols, figsize=(2.5 * ncols, 2.5 * num_chars))
    if num_chars == 1:
        axes = axes[np.newaxis, :]

    for i, r in enumerate(results):
        imgs = [r["frame0"], r["frame2"], r["gt1"], r["pred1"], r["gt3"], r["pred3"]]
        for j, img in enumerate(imgs):
            axes[i, j].imshow(to_display(img))
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(col_titles[j], fontsize=8)

    fig.suptitle(f"Joint Evaluation 0,2->1,3 - {run_string}", fontsize=12, y=1.0)
    fig.tight_layout()
    path = os.path.join(out_base, "comparison_full.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def save_target_focus_grid(results, out_base):
    """Secondary thesis figure comparing both predicted targets."""
    num_chars = len(results)
    col_titles = ["frame0", "frame2", "GT1", "Pred1", "GT3", "Pred3"]
    ncols = len(col_titles)
    fig, axes = plt.subplots(num_chars, ncols, figsize=(2.5 * ncols, 2.5 * num_chars))
    if num_chars == 1:
        axes = axes[np.newaxis, :]

    for i, r in enumerate(results):
        imgs = [r["frame0"], r["frame2"], r["gt1"], r["pred1"], r["gt3"], r["pred3"]]
        for j, img in enumerate(imgs):
            axes[i, j].imshow(to_display(img))
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(col_titles[j], fontsize=9)

    fig.suptitle("Joint Targets Comparison", fontsize=11, y=1.0)
    fig.tight_layout()
    path = os.path.join(out_base, "targets_comparison.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def save_individual_pngs(results, img_dir):
    for r in results:
        i = r["idx"]
        save_png(r["frame0"], os.path.join(img_dir, f"joint_char_{i:03d}_input_frame0.png"))
        save_png(r["frame2"], os.path.join(img_dir, f"joint_char_{i:03d}_input_frame2.png"))
        save_png(r["gt1"], os.path.join(img_dir, f"joint_char_{i:03d}_gt_frame1.png"))
        save_png(r["pred1"], os.path.join(img_dir, f"joint_char_{i:03d}_pred_frame1.png"))
        save_png(r["gt3"], os.path.join(img_dir, f"joint_char_{i:03d}_gt_frame3.png"))
        save_png(r["pred3"], os.path.join(img_dir, f"joint_char_{i:03d}_pred_frame3.png"))
    print(f"Saved: {img_dir}/ ({len(results) * 6} images)")


# ===========================================================================
# Main
# ===========================================================================

def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluate_phase2a_full.py <run_string>")
        sys.exit(1)

    run_string = sys.argv[1]
    model_path = os.path.join("output", run_string, "saved-model")
    out_base = os.path.join("eval_output", run_string, "joint_eval_full")
    img_dir = os.path.join(out_base, "images")
    os.makedirs(img_dir, exist_ok=True)

    print(f"Loading generator from {model_path}...")
    generator = tf.keras.models.load_model(model_path)

    print("Loading test images...")
    characters = load_test_images()
    print(f"Found {len(characters)} test characters.\n")

    print("Running joint inference (0,2 -> 1,3) for {} characters...".format(len(characters)))
    results = run_joint_inference(generator, characters)

    # Tables to console
    generate_tables(results)

    # CSVs
    print()
    write_csvs(results, out_base)

    # Figures
    save_comparison_grid(results, out_base, run_string)
    save_target_focus_grid(results, out_base)
    save_individual_pngs(results, img_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
