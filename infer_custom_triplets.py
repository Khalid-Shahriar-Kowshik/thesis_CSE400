"""
Run custom 3-frame temporal inference on explicit index triplets.

Example:
    python infer_custom_triplets.py --run-string 20260405-091623 --triplet 29,30,31

For each triplet {a,b,c}:
- input image:   b (middle index)
- target images: a and c
- outputs:       predicted previous and next frame from input b
"""

import argparse
import csv
import os
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input

from util.dataset_utils import denormalize, load_image

IMAGE_SIZE = 64
INPUT_CHANNELS = 4
OUTPUT_CHANNELS = 4


def parse_triplet(text: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Triplet '{text}' must contain exactly 3 comma-separated indices")
    a, b, c = [int(p) for p in parts]
    return a, b, c


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def latest_run_with_saved_model(output_root: str = "output") -> str:
    candidates = []
    if not os.path.isdir(output_root):
        raise FileNotFoundError("No output directory found")

    for run in os.listdir(output_root):
        run_dir = os.path.join(output_root, run)
        model_dir = os.path.join(run_dir, "saved-model")
        if os.path.isdir(run_dir) and os.path.isdir(model_dir):
            candidates.append((os.path.getmtime(run_dir), run))

    if not candidates:
        raise FileNotFoundError("No run folder with saved-model found under output/")

    candidates.sort(reverse=True)
    return candidates[0][1]


def to_uint8(image: tf.Tensor) -> tf.Tensor:
    return tf.cast(tf.clip_by_value(denormalize(image), 0, 255), tf.uint8)


def save_png(image: tf.Tensor, path: str) -> None:
    tf.io.write_file(path, tf.image.encode_png(to_uint8(image)))


def load_rgb(path: str) -> tf.Tensor:
    image = load_image(path, IMAGE_SIZE, INPUT_CHANNELS, OUTPUT_CHANNELS)
    if image is None:
        raise FileNotFoundError(f"Could not load image at {path}")
    return image[..., :3]


def predict_neighbors(generator, input_rgb: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    output = generator(input_rgb[tf.newaxis, ...], training=False)[0]
    tf.debugging.assert_equal(tf.shape(output)[-1], 6)
    pred_prev = output[..., :3]
    pred_next = output[..., 3:6]
    return pred_prev, pred_next


def _inception_features(images: List[tf.Tensor], inception_model: tf.keras.Model) -> np.ndarray:
    if not images:
        raise ValueError("No images supplied for FID feature extraction")

    batch = tf.stack(images, axis=0)
    # Convert from [-1, 1] RGB to InceptionV3 input space.
    batch = tf.clip_by_value((batch + 1.0) * 127.5, 0.0, 255.0)
    batch = tf.image.resize(batch, [299, 299], method="bilinear")
    batch = preprocess_input(batch)
    features = inception_model(batch, training=False)
    return features.numpy().astype(np.float64)


def _sqrtm_psd(matrix: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    matrix = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.clip(eigenvalues, a_min=0.0, a_max=None)
    return (eigenvectors * np.sqrt(eigenvalues + eps)) @ eigenvectors.T


def _covariance(features: np.ndarray) -> np.ndarray:
    cov = np.cov(features, rowvar=False, bias=True)
    if np.ndim(cov) == 0:
        dim = features.shape[1]
        return np.zeros((dim, dim), dtype=np.float64)
    return cov.astype(np.float64)


def compute_fid(real_features: np.ndarray, fake_features: np.ndarray, eps: float = 1e-6) -> float:
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = _covariance(real_features)
    sigma_fake = _covariance(fake_features)

    diff = mu_real - mu_fake
    sigma_real = sigma_real + np.eye(sigma_real.shape[0]) * eps
    sigma_fake = sigma_fake + np.eye(sigma_fake.shape[0]) * eps

    sqrt_sigma_real = _sqrtm_psd(sigma_real, eps)
    middle = sqrt_sigma_real @ sigma_fake @ sqrt_sigma_real
    covmean = _sqrtm_psd(middle, eps)

    fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
    return float(np.real(fid))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-string", default=None,
                        help="Run folder under output/. If omitted, latest run with saved-model is used.")
    parser.add_argument("--dataset-dir", default=os.path.join("datasets", "rpg-maker-xp", "test", "1-left"),
                        help="Folder containing numbered PNG files (e.g. 29.png, 30.png, 31.png)")
    parser.add_argument("--triplet", action="append", required=True,
                        help="Triplet a,b,c where b is input and a/c are expected neighbors. Repeat for multiple sets.")
    parser.add_argument("--no-prefer-best", action="store_true", default=False,
                        help="If set, always load output/<run>/saved-model even when best-saved-model exists.")
    args = parser.parse_args()

    run_string = args.run_string or latest_run_with_saved_model("output")
    default_model_path = os.path.join("output", run_string, "saved-model")
    best_model_path = os.path.join("output", run_string, "best-saved-model")

    model_path = default_model_path
    if not args.no_prefer_best and os.path.isdir(best_model_path):
        model_path = best_model_path

    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not os.path.isdir(args.dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")

    print(f"Loading generator from: {model_path}")
    generator = tf.keras.models.load_model(model_path)

    input_shape = generator.input_shape
    output_shape = generator.output_shape
    if input_shape[-1] != 3:
        raise ValueError(
            f"This script expects a single-input temporal model with generator input channels=3, got {input_shape[-1]}"
        )
    if output_shape[-1] != 6:
        raise ValueError(
            f"This script expects generator output channels=6 (prev+next RGB), got {output_shape[-1]}"
        )

    triplets: List[Tuple[int, int, int]] = [parse_triplet(t) for t in args.triplet]

    out_base = os.path.join("eval_output", run_string, "custom_triplets")
    ensure_dir(out_base)

    csv_path = os.path.join(out_base, "metrics.csv")
    rows = []
    gt_prev_images: List[tf.Tensor] = []
    gt_next_images: List[tf.Tensor] = []
    pred_prev_images: List[tf.Tensor] = []
    pred_next_images: List[tf.Tensor] = []

    for idx, (left_i, mid_i, right_i) in enumerate(triplets):
        left_path = os.path.join(args.dataset_dir, f"{left_i}.png")
        mid_path = os.path.join(args.dataset_dir, f"{mid_i}.png")
        right_path = os.path.join(args.dataset_dir, f"{right_i}.png")

        for p in [left_path, mid_path, right_path]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing file for triplet: {p}")

        gt_prev = load_rgb(left_path)
        input_mid = load_rgb(mid_path)
        gt_next = load_rgb(right_path)

        pred_prev, pred_next = predict_neighbors(generator, input_mid)

        gt_prev_images.append(gt_prev)
        gt_next_images.append(gt_next)
        pred_prev_images.append(pred_prev)
        pred_next_images.append(pred_next)

        l1_prev = float(tf.reduce_mean(tf.abs(pred_prev - gt_prev)))
        l1_next = float(tf.reduce_mean(tf.abs(pred_next - gt_next)))

        rows.append({
            "triplet": f"{left_i},{mid_i},{right_i}",
            "input_index": mid_i,
            "target_prev_index": left_i,
            "target_next_index": right_i,
            "l1_prev": f"{l1_prev:.6f}",
            "l1_next": f"{l1_next:.6f}",
            "l1_avg": f"{((l1_prev + l1_next) / 2.0):.6f}",
        })

        prefix = f"set_{idx:03d}_{left_i}_{mid_i}_{right_i}"
        save_png(input_mid, os.path.join(out_base, f"{prefix}_input_{mid_i}.png"))
        save_png(gt_prev, os.path.join(out_base, f"{prefix}_gt_prev_{left_i}.png"))
        save_png(pred_prev, os.path.join(out_base, f"{prefix}_pred_prev_from_{mid_i}.png"))
        save_png(gt_next, os.path.join(out_base, f"{prefix}_gt_next_{right_i}.png"))
        save_png(pred_next, os.path.join(out_base, f"{prefix}_pred_next_from_{mid_i}.png"))

        fig = plt.figure(figsize=(20, 4))
        titles = [
            f"Input {mid_i}",
            f"GT prev {left_i}",
            f"Pred prev from {mid_i}",
            f"GT next {right_i}",
            f"Pred next from {mid_i}",
        ]
        images = [input_mid, gt_prev, pred_prev, gt_next, pred_next]

        for col, (title, image) in enumerate(zip(titles, images), start=1):
            plt.subplot(1, 5, col)
            plt.title(title, fontsize=12)
            plt.imshow(tf.clip_by_value(image * 0.5 + 0.5, 0.0, 1.0))
            plt.axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(out_base, f"{prefix}_panel.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(
            f"Triplet {left_i},{mid_i},{right_i} done | "
            f"L1 prev={l1_prev:.4f}, L1 next={l1_next:.4f}"
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    inception_model = InceptionV3(include_top=False, pooling="avg", weights="imagenet")

    real_prev_features = _inception_features(gt_prev_images, inception_model)
    fake_prev_features = _inception_features(pred_prev_images, inception_model)
    real_next_features = _inception_features(gt_next_images, inception_model)
    fake_next_features = _inception_features(pred_next_images, inception_model)

    fid_prev = compute_fid(real_prev_features, fake_prev_features)
    fid_next = compute_fid(real_next_features, fake_next_features)
    fid_all = compute_fid(
        np.concatenate([real_prev_features, real_next_features], axis=0),
        np.concatenate([fake_prev_features, fake_next_features], axis=0),
    )

    summary_path = os.path.join(out_base, "metrics_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["num_triplets", "num_images", "fid_prev", "fid_next", "fid_all"])
        writer.writeheader()
        writer.writerow({
            "num_triplets": len(rows),
            "num_images": len(rows) * 2,
            "fid_prev": f"{fid_prev:.6f}",
            "fid_next": f"{fid_next:.6f}",
            "fid_all": f"{fid_all:.6f}",
        })

    print(f"\nSaved custom triplet outputs to: {out_base}")
    print(f"Saved metrics CSV: {csv_path}")
    print(f"Saved summary CSV: {summary_path}")
    print(f"FID prev={fid_prev:.4f}, next={fid_next:.4f}, all={fid_all:.4f}")


if __name__ == "__main__":
    main()
