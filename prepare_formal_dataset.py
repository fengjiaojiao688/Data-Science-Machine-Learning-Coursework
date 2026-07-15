r"""Prepare the 12,000-image Amazon Fashion dataset for modeling.

One-click Windows defaults:
    project = E:\deep_learning_formal

Outputs are checkpointed and resumable.  No pretrained model is used.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image
from tqdm import tqdm


SEED = 42
CHECKPOINT_EVERY = 250
COLORS = ["#979998", "#EFBC91", "#DDDDDF", "#C69287", "#E4CD87", "#E79A90", "#FAE5B8"]


def parse_args() -> argparse.Namespace:
    default = Path(r"E:\deep_learning_formal") if os.name == "nt" else Path("/root/深度学习")
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=default)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-side", type=int, default=512)
    return parser.parse_args()


def atomic_csv(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def resize_for_features(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def border_mask(height: int, width: int) -> np.ndarray:
    margin = max(3, round(min(height, width) * 0.07))
    mask = np.zeros((height, width), dtype=bool)
    mask[:margin, :] = True
    mask[-margin:, :] = True
    mask[:, :margin] = True
    mask[:, -margin:] = True
    return mask


def entropy(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    counts = np.histogram(values, bins=32, range=(0, 256))[0].astype(float)
    probabilities = counts[counts > 0] / max(counts.sum(), 1.0)
    return float(-(probabilities * np.log2(probabilities)).sum())


def build_foreground_mask(image: np.ndarray) -> tuple[np.ndarray, dict]:
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = border_mask(height, width)
    border_pixels = lab[border]
    background_color = np.median(border_pixels, axis=0)
    border_distance = np.linalg.norm(border_pixels - background_color, axis=1)
    threshold = float(np.clip(np.percentile(border_distance, 95) + 6.0, 12.0, 35.0))
    distance = np.linalg.norm(lab - background_color, axis=2)
    raw_mask = (distance > threshold).astype(np.uint8)

    kernel_size = max(3, round(min(height, width) * 0.012))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    min_area = max(20, round(height * width * 0.0005))
    components = []
    mask = np.zeros_like(cleaned)
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area >= min_area:
            mask[labels == component] = 1
            components.append(area)

    total_area = int(mask.sum())
    area_ratio = total_area / float(height * width)
    quality = "ok" if 0.01 <= area_ratio <= 0.95 else "review"
    information = {
        "mask_threshold_lab": threshold,
        "foreground_component_count": len(components),
        "foreground_fragmentation": (
            1.0 - max(components) / sum(components) if components else float("nan")
        ),
        "mask_quality": quality,
    }
    return mask.astype(bool), information


def extract_one(item: dict, image_dir: Path, max_side: int) -> dict:
    asin = str(item["parent_asin"])
    image_path = image_dir / str(item["file_name"])
    try:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("OpenCV could not decode image")
        image = resize_for_features(image, max_side)
        height, width = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask, mask_info = build_foreground_mask(image)
        background = ~mask
        foreground_count = int(mask.sum())
        background_count = int(background.sum())
        if foreground_count == 0 or background_count == 0:
            raise ValueError("foreground/background mask is empty")

        foreground_gray = gray[mask].astype(float)
        background_gray = gray[background].astype(float)
        foreground_bgr = image[mask].astype(float)
        background_bgr = image[background].astype(float)
        edges = cv2.Canny(gray, 80, 160) > 0

        y_coordinates, x_coordinates = np.where(mask)
        centroid_x = float(x_coordinates.mean() / max(width - 1, 1))
        centroid_y = float(y_coordinates.mean() / max(height - 1, 1))
        x_min, x_max = int(x_coordinates.min()), int(x_coordinates.max())
        y_min, y_max = int(y_coordinates.min()), int(y_coordinates.max())
        bbox_width = (x_max - x_min + 1) / width
        bbox_height = (y_max - y_min + 1) / height
        border_touches = sum(
            [x_min <= 1, y_min <= 1, x_max >= width - 2, y_max >= height - 2]
        )

        foreground_mean_bgr = foreground_bgr.mean(axis=0)
        background_mean_bgr = background_bgr.mean(axis=0)
        brightness_difference = abs(foreground_gray.mean() - background_gray.mean()) / 255.0
        color_difference = np.linalg.norm(foreground_mean_bgr - background_mean_bgr) / (255 * math.sqrt(3))

        row = {
            "parent_asin": asin,
            "file_name": str(item["file_name"]),
            "feature_width": width,
            "feature_height": height,
            # Contrast
            "contrast_brightness_difference": float(brightness_difference),
            "contrast_color_difference": float(color_difference),
            "contrast_foreground_saturation": float(hsv[:, :, 1][mask].mean() / 255.0),
            "contrast_edge_strength": float(edges[mask].mean()),
            "contrast_sharpness_log": float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())),
            # Composition
            "composition_foreground_area": float(foreground_count / (height * width)),
            "composition_centroid_x": centroid_x,
            "composition_centroid_y": centroid_y,
            "composition_horizontal_offset": float(centroid_x - 0.5),
            "composition_vertical_offset": float(centroid_y - 0.5),
            "composition_center_distance": float(math.hypot(centroid_x - 0.5, centroid_y - 0.5)),
            "composition_bbox_width": float(bbox_width),
            "composition_bbox_height": float(bbox_height),
            "composition_bbox_area": float(bbox_width * bbox_height),
            "composition_border_touch_count": int(border_touches),
            "composition_image_aspect_ratio": float(width / height),
            # Distraction
            "distraction_background_edge_density": float(edges[background].mean()),
            "distraction_background_entropy": entropy(gray[background]),
            "distraction_background_brightness_std": float(background_gray.std() / 255.0),
            "distraction_background_color_std": float(background_bgr.std(axis=0).mean() / 255.0),
            "distraction_component_count_log": float(np.log1p(mask_info["foreground_component_count"])),
            "distraction_fragmentation": float(mask_info["foreground_fragmentation"]),
            "mask_threshold_lab": float(mask_info["mask_threshold_lab"]),
            "mask_quality": mask_info["mask_quality"],
            "feature_error": "",
        }
        return row
    except Exception as exc:
        return {
            "parent_asin": asin,
            "file_name": str(item.get("file_name", "")),
            "mask_quality": "error",
            "feature_error": f"{type(exc).__name__}: {exc}",
        }


def extract_features(
    metadata: pd.DataFrame,
    image_dir: Path,
    output_path: Path,
    workers: int,
    max_side: int,
) -> pd.DataFrame:
    if output_path.exists():
        existing = pd.read_csv(output_path)
        print(f"Resuming feature checkpoint: {len(existing):,} rows")
    else:
        existing = pd.DataFrame()
    completed = set(existing.get("parent_asin", pd.Series(dtype=str)).astype(str))
    rows = existing.to_dict("records") if not existing.empty else []
    remaining = [
        item
        for item in metadata.to_dict("records")
        if str(item["parent_asin"]) not in completed
    ]

    progress = tqdm(total=len(metadata), initial=len(rows), desc="A-C-D features")
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = executor.map(
            lambda item: extract_one(item, image_dir, max_side),
            remaining,
        )
        for result in futures:
            rows.append(result)
            progress.update(1)
            if len(rows) % CHECKPOINT_EVERY == 0:
                atomic_csv(pd.DataFrame(rows), output_path)
                progress.set_postfix(checkpoint=len(rows))
    progress.close()
    features = pd.DataFrame(rows)
    atomic_csv(features, output_path)
    print(f"Feature extraction elapsed: {(time.time() - start) / 60:.1f} minutes")
    return features


def stratified_split(labels: pd.Series) -> pd.Series:
    rng = np.random.default_rng(SEED)
    split = pd.Series(index=labels.index, dtype="object")
    for label in sorted(labels.unique()):
        indices = labels.index[labels == label].to_numpy(copy=True)
        rng.shuffle(indices)
        count = len(indices)
        test_count = round(count * 0.15)
        validation_count = round(count * 0.15)
        split.loc[indices[:test_count]] = "test"
        split.loc[indices[test_count : test_count + validation_count]] = "validation"
        split.loc[indices[test_count + validation_count :]] = "train"
    return split


def build_manifest(metadata: pd.DataFrame, features: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    successful = features[features["feature_error"].fillna("") == ""].copy()
    merged = metadata.merge(successful, on=["parent_asin", "file_name"], how="inner", validate="one_to_one")
    q30, q70 = metadata["rating_number"].quantile([0.30, 0.70]).tolist()
    merged["label"] = np.select(
        [merged["rating_number"] <= q30, merged["rating_number"] >= q70],
        [0, 1],
        default=-1,
    ).astype(int)
    model = merged[merged["label"].isin([0, 1])].copy().reset_index(drop=True)
    model["split"] = stratified_split(model["label"])
    model["log_rating_number"] = np.log1p(model["rating_number"].astype(float))

    atomic_csv(model, output_dir / "model_manifest.csv")
    split_dir = output_dir / "splits"
    for split_name in ["train", "validation", "test"]:
        atomic_csv(model[model["split"] == split_name], split_dir / f"{split_name}.csv")

    summary = pd.DataFrame(
        [
            {"item": "raw_metadata_rows", "value": len(metadata)},
            {"item": "feature_success_rows", "value": len(successful)},
            {"item": "feature_error_rows", "value": int((features["feature_error"].fillna("") != "").sum())},
            {"item": "q30_threshold", "value": q30},
            {"item": "q70_threshold", "value": q70},
            {"item": "model_rows", "value": len(model)},
            {"item": "low_attention_rows", "value": int((model["label"] == 0).sum())},
            {"item": "high_attention_rows", "value": int((model["label"] == 1).sum())},
            {"item": "train_rows", "value": int((model["split"] == "train").sum())},
            {"item": "validation_rows", "value": int((model["split"] == "validation").sum())},
            {"item": "test_rows", "value": int((model["split"] == "test").sum())},
            {"item": "seed", "value": SEED},
        ]
    )
    atomic_csv(summary, output_dir / "preprocessing_summary.csv")
    return model


def configure_font() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    selected = next((font for font in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"] if font in installed), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def save_label_figure(model: pd.DataFrame, output_path: Path) -> None:
    configure_font()
    counts = model["label"].map({0: "低关注度\n(rating≤2)", 1: "高关注度\n(rating≥9)"}).value_counts()
    counts = counts.reindex(["低关注度\n(rating≤2)", "高关注度\n(rating≥9)"])
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    bars = axis.bar(counts.index, counts.values, color=[COLORS[1], COLORS[5]], width=0.58)
    axis.set_title("正式建模样本的标签分布", fontsize=15, fontweight="bold", pad=14)
    axis.set_ylabel("样本数")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=COLORS[2], linewidth=0.8)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, counts.values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 35, f"{value:,}", ha="center", fontweight="bold")
    fig.text(0.5, 0.01, f"注：中间区间样本不进入主分类任务；固定随机种子={SEED}。", ha="center", fontsize=9.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_mask_diagnostic(
    model: pd.DataFrame,
    image_dir: Path,
    output_path: Path,
    max_side: int,
) -> None:
    configure_font()
    candidates = model[model["mask_quality"] == "ok"].copy()
    candidates["area_group"] = pd.qcut(
        candidates["composition_foreground_area"],
        q=3,
        labels=False,
        duplicates="drop",
    )
    samples = pd.concat(
        [
            group.sample(n=min(2, len(group)), random_state=SEED)
            for _, group in candidates.groupby("area_group", sort=True)
        ],
        ignore_index=True,
    ).head(6)

    fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.8))
    fig.subplots_adjust(left=0.025, right=0.985, top=0.90, bottom=0.035, wspace=0.08, hspace=0.27)
    fig.suptitle("白底商品图的主体掩膜诊断样例", fontsize=16, fontweight="bold", y=0.965)
    for sample_index, (_, row) in enumerate(samples.iterrows()):
        image = cv2.imread(str(image_dir / str(row["file_name"])), cv2.IMREAD_COLOR)
        image = resize_for_features(image, max_side)
        mask, _ = build_foreground_mask(image)
        original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        overlay = original.copy()
        tint = np.array([231, 154, 144], dtype=np.float32)
        overlay[mask] = (0.78 * overlay[mask] + 0.22 * tint).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.drawContours(overlay_bgr, contours, -1, (135, 146, 198), 2)
        overlay = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        row_index = sample_index // 2
        col_index = (sample_index % 2) * 2
        axes[row_index, col_index].imshow(original)
        axes[row_index, col_index].set_title("原图", fontsize=10)
        axes[row_index, col_index + 1].imshow(overlay)
        axes[row_index, col_index + 1].set_title(
            f"主体掩膜（面积={row['composition_foreground_area']:.2f}）",
            fontsize=9.5,
        )
        for axis in [axes[row_index, col_index], axes[row_index, col_index + 1]]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(COLORS[2])
                spine.set_linewidth(1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    project = args.project.expanduser().resolve()
    metadata_path = project / "data/processed/formal_metadata.csv"
    image_dir = project / "data/raw/images"
    processed_dir = project / "data/processed"
    figure_dir = project / "outputs/figures"
    metadata = pd.read_csv(metadata_path)

    print("===== FORMAL DATA PREPARATION =====")
    print(f"Project: {project}")
    print(f"Metadata rows: {len(metadata):,}")
    print(f"Workers: {args.workers}")
    features = extract_features(
        metadata,
        image_dir,
        processed_dir / "formal_acd_features.csv",
        args.workers,
        args.max_side,
    )
    model = build_manifest(metadata, features, processed_dir)
    save_label_figure(model, figure_dir / "figure_3_4_formal_label_distribution.png")
    save_mask_diagnostic(
        model,
        image_dir,
        figure_dir / "figure_4_1_foreground_mask_diagnostic.png",
        args.max_side,
    )

    print("\n===== PREPARATION RESULT =====")
    print(model.groupby(["split", "label"]).size().to_string())
    print(f"Manifest: {processed_dir / 'model_manifest.csv'}")
    print(f"Features: {processed_dir / 'formal_acd_features.csv'}")
    print(f"Summary: {processed_dir / 'preprocessing_summary.csv'}")


if __name__ == "__main__":
    main()
