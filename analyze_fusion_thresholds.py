r"""Validation-selected threshold analysis for the image + C-C-D fusion model.

The decision threshold is selected exclusively on the validation split and is
then frozen before test evaluation. The test labels never participate in
threshold selection.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

from train_fusion_model import (
    ImageCCDFusionModel,
    evaluate,
    get_feature_columns,
    make_loader,
)
from train_image_cnn import (
    PALETTE,
    build_transforms,
    resolve_device,
    save_json,
    set_reproducibility,
    smoke_subset,
    style_axis,
)


def parse_args() -> argparse.Namespace:
    default_project = Path(r"E:\deep_learning_formal") if os.name == "nt" else Path("/root/深度学习")
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=default_project)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--memory-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.005)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def metrics_at_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int | list[list[int]]]:
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = confusion_matrix(labels.astype(np.int64), predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "predicted_high": int(predictions.sum()),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "confusion_matrix": matrix.tolist(),
    }


def build_threshold_grid(minimum: float, maximum: float, step: float) -> np.ndarray:
    if not 0 <= minimum < maximum <= 1:
        raise ValueError("Threshold range must satisfy 0 <= min < max <= 1")
    if step <= 0:
        raise ValueError("--threshold-step must be positive")
    grid = np.arange(minimum, maximum + step / 2, step, dtype=np.float64)
    grid = np.unique(np.concatenate((grid, np.array([0.5], dtype=np.float64))))
    return grid[(grid >= minimum) & (grid <= maximum)]


def sweep_thresholds(labels: np.ndarray, probabilities: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in grid:
        metrics = metrics_at_threshold(labels, probabilities, float(threshold))
        rows.append({
            key: value
            for key, value in metrics.items()
            if key not in {"confusion_matrix", "roc_auc", "pr_auc"}
        })
    return pd.DataFrame(rows)


def select_threshold(sweep: pd.DataFrame, metric: str) -> float:
    """Maximize a validation metric; break numerical ties by proximity to 0.5."""
    if metric not in sweep.columns:
        raise KeyError(metric)
    best_value = float(sweep[metric].max())
    candidates = sweep[np.isclose(sweep[metric], best_value, rtol=0, atol=1e-12)].copy()
    candidates["distance_from_half"] = (candidates["threshold"] - 0.5).abs()
    candidates = candidates.sort_values(["distance_from_half", "threshold"])
    return float(candidates.iloc[0]["threshold"])


def plot_threshold_curves(
    sweep: pd.DataFrame,
    selected_f1: float,
    selected_balanced: float,
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8.4, 5.4))
    axis.plot(sweep["threshold"], sweep["precision"], color=PALETTE["gray"], label="Precision")
    axis.plot(sweep["threshold"], sweep["recall"], color=PALETTE["salmon"], label="Recall")
    axis.plot(sweep["threshold"], sweep["f1"], color=PALETTE["gold"], linewidth=2.3, label="F1")
    axis.plot(sweep["threshold"], sweep["balanced_accuracy"], color=PALETTE["rose"], label="Balanced accuracy")
    axis.axvline(0.5, color=PALETTE["light_gray"], linestyle="--", linewidth=1.6, label="Default threshold = 0.5")
    axis.axvline(selected_f1, color=PALETTE["text"], linestyle=":", linewidth=2.0, label=f"Max F1 = {selected_f1:.3f}")
    axis.axvline(selected_balanced, color=PALETTE["peach"], linestyle="-.", linewidth=2.0, label=f"Max balanced accuracy = {selected_balanced:.3f}")
    axis.set(
        xlabel="Decision threshold",
        ylabel="Validation metric",
        title="Fusion Model Validation Threshold Sensitivity",
        xlim=(float(sweep["threshold"].min()), float(sweep["threshold"].max())),
        ylim=(0, 1),
    )
    axis.legend(frameon=False, ncol=2)
    style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_pair(
    labels: np.ndarray,
    probabilities: np.ndarray,
    selected_f1: float,
    selected_balanced: float,
    output: Path,
) -> None:
    thresholds = [0.5, selected_f1, selected_balanced]
    titles = [
        "Default threshold (0.5)",
        f"Validation max-F1 ({selected_f1:.3f})",
        f"Validation max-balanced ({selected_balanced:.3f})",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.7, 4.6))
    maximum = 0
    matrices = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(np.int64)
        matrix = confusion_matrix(labels.astype(np.int64), predictions, labels=[0, 1])
        matrices.append(matrix)
        maximum = max(maximum, int(matrix.max()))
    for axis, matrix, title in zip(axes, matrices, titles):
        image = axis.imshow(matrix, cmap="Greys", vmin=0, vmax=maximum)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", fontsize=14, fontweight="bold")
        axis.set_xticks([0, 1], labels=["Low", "High"])
        axis.set_yticks([0, 1], labels=["Low", "High"])
        axis.set(xlabel="Predicted label", ylabel="True label", title=title)
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    fig.suptitle("Fusion Model Test Confusion Matrices", fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.91, bottom=0.12, top=0.84, wspace=0.28)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.device = "cpu"
        args.num_workers = 0
        args.batch_size = min(args.batch_size, 32)
    set_reproducibility(args.seed)
    project = args.project.expanduser().resolve()
    checkpoint_path = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else project / "outputs/image_ccd_fusion/best_model.pt"
    )
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else project / "outputs/fusion_threshold_analysis"
    )
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device, args.memory_fraction)
    use_amp = device.type == "cuda"

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("pretrained_model_used") is not False:
        raise RuntimeError("Checkpoint does not explicitly record pretrained_model_used=False")

    manifest_path = project / "data/processed/model_manifest.csv"
    image_dir = project / "data/raw/images"
    data = pd.read_csv(manifest_path)
    if len(data) != 7_657:
        raise RuntimeError(f"Expected 7,657 frozen rows, found {len(data):,}")
    manifest_columns = get_feature_columns(data)
    feature_columns = list(checkpoint["feature_columns"])
    if feature_columns != manifest_columns:
        raise RuntimeError("Checkpoint and manifest C-C-D feature columns differ")
    feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    feature_std = np.asarray(checkpoint["feature_standard_deviation"], dtype=np.float32)

    rows = {
        name: data[data["split"] == name].copy().reset_index(drop=True)
        for name in ["validation", "test"]
    }
    if args.smoke_test:
        rows = {name: smoke_subset(frame, per_class=32) for name, frame in rows.items()}

    _, evaluation_transform = build_transforms(args.image_size, "none")
    loaders = {
        name: make_loader(
            rows[name],
            image_dir,
            feature_columns,
            feature_mean,
            feature_std,
            evaluation_transform,
            args.batch_size,
            False,
            args.num_workers,
            args.seed,
        )
        for name in ["validation", "test"]
    }

    model = ImageCCDFusionModel(len(feature_columns), dropout=0.30)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()

    _, validation_labels, validation_probabilities, validation_indices = evaluate(
        model, loaders["validation"], criterion, device, use_amp
    )
    _, test_labels, test_probabilities, test_indices = evaluate(
        model, loaders["test"], criterion, device, use_amp
    )

    grid = build_threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)
    sweep = sweep_thresholds(validation_labels, validation_probabilities, grid)
    selected_threshold_f1 = select_threshold(sweep, "f1")
    selected_threshold_balanced = select_threshold(sweep, "balanced_accuracy")

    validation_default = metrics_at_threshold(validation_labels, validation_probabilities, 0.5)
    validation_selected_f1 = metrics_at_threshold(validation_labels, validation_probabilities, selected_threshold_f1)
    validation_selected_balanced = metrics_at_threshold(validation_labels, validation_probabilities, selected_threshold_balanced)
    test_default = metrics_at_threshold(test_labels, test_probabilities, 0.5)
    test_selected_f1 = metrics_at_threshold(test_labels, test_probabilities, selected_threshold_f1)
    test_selected_balanced = metrics_at_threshold(test_labels, test_probabilities, selected_threshold_balanced)

    results = {
        "analysis": "validation_selected_f1_threshold",
        "checkpoint": str(checkpoint_path),
        "selection_split": "validation",
        "test_used_for_threshold_selection": False,
        "selection_metrics": ["F1", "balanced_accuracy"],
        "grid": {
            "minimum": args.threshold_min,
            "maximum": args.threshold_max,
            "step": args.threshold_step,
            "count": len(grid),
        },
        "default_threshold": 0.5,
        "selected_threshold_f1": selected_threshold_f1,
        "selected_threshold_balanced_accuracy": selected_threshold_balanced,
        "validation_default": validation_default,
        "validation_selected_f1": validation_selected_f1,
        "validation_selected_balanced_accuracy": validation_selected_balanced,
        "test_default": test_default,
        "test_selected_f1": test_selected_f1,
        "test_selected_balanced_accuracy": test_selected_balanced,
        "smoke_test": args.smoke_test,
    }

    sweep.to_csv(output / "validation_threshold_sweep.csv", index=False, encoding="utf-8-sig")
    save_json(results, output / "threshold_metrics.json")

    validation_output = rows["validation"].iloc[validation_indices].reset_index(drop=True)[
        ["parent_asin", "file_name", "rating_number", "label", "split"]
    ].copy()
    validation_output["probability_high"] = validation_probabilities
    validation_output["prediction_default_0_5"] = (validation_probabilities >= 0.5).astype(int)
    validation_output["prediction_selected_f1"] = (validation_probabilities >= selected_threshold_f1).astype(int)
    validation_output["prediction_selected_balanced_accuracy"] = (validation_probabilities >= selected_threshold_balanced).astype(int)
    validation_output.to_csv(output / "validation_predictions.csv", index=False, encoding="utf-8-sig")

    test_output = rows["test"].iloc[test_indices].reset_index(drop=True)[
        ["parent_asin", "file_name", "rating_number", "label", "split"]
    ].copy()
    test_output["probability_high"] = test_probabilities
    test_output["prediction_default_0_5"] = (test_probabilities >= 0.5).astype(int)
    test_output["prediction_selected_f1"] = (test_probabilities >= selected_threshold_f1).astype(int)
    test_output["prediction_selected_balanced_accuracy"] = (test_probabilities >= selected_threshold_balanced).astype(int)
    test_output.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")

    plot_threshold_curves(sweep, selected_threshold_f1, selected_threshold_balanced, output / "validation_threshold_curves.png")
    plot_confusion_pair(test_labels, test_probabilities, selected_threshold_f1, selected_threshold_balanced, output / "test_confusion_threshold_comparison.png")

    print("===== FUSION THRESHOLD ANALYSIS =====")
    print(f"Checkpoint: {checkpoint_path}")
    print("Threshold selected on: VALIDATION ONLY")
    print(f"Selected threshold (max validation F1): {selected_threshold_f1:.3f}")
    print(f"Selected threshold (max validation balanced accuracy): {selected_threshold_balanced:.3f}")
    print("Validation at 0.5:", json.dumps(validation_default, ensure_ascii=False))
    print("Validation max-F1:", json.dumps(validation_selected_f1, ensure_ascii=False))
    print("Validation max-balanced:", json.dumps(validation_selected_balanced, ensure_ascii=False))
    print("Test at 0.5:", json.dumps(test_default, ensure_ascii=False))
    print("Test max-F1:", json.dumps(test_selected_f1, ensure_ascii=False))
    print("Test max-balanced:", json.dumps(test_selected_balanced, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
