r"""Paired stratified bootstrap and unified error analysis for all models.

This script reads frozen test prediction CSV files only. It does not train or
load a neural network and does not require a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


PALETTE = ["#979998", "#EFBC91", "#DDDDDF", "#C69287", "#E4CD87", "#E79A90", "#FAE5B8"]
TEXT = "#4B4B4B"

DEFAULT_MODELS = OrderedDict(
    [
        ("logistic", ("Logistic regression", "outputs/logistic_regression")),
        ("ccd_mlp", ("C-C-D MLP", "outputs/ccd_mlp")),
        ("cnn_aug", ("CNN + augmentation", "outputs/image_cnn")),
        ("cnn_noaug", ("CNN, no augmentation", "outputs/image_cnn_noaug")),
        ("cnn_shallow", ("Shallow CNN, no augmentation", "outputs/image_cnn_shallow_noaug")),
        ("fusion", ("Image + C-C-D fusion", "outputs/image_ccd_fusion")),
    ]
)

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def parse_args() -> argparse.Namespace:
    default_project = Path(r"E:\deep_learning_formal") if os.name == "nt" else Path("/root/深度学习")
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=default_project)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--model-spec",
        action="append",
        default=None,
        metavar="KEY=PATH",
        help="Override defaults; may be repeated. PATH is a model output directory or prediction CSV.",
    )
    parser.add_argument("--reference-model", default="fusion")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-error-images", type=int, default=12)
    return parser.parse_args()


def model_label(key: str) -> str:
    return DEFAULT_MODELS.get(key, (key.replace("_", " ").title(), ""))[0]


def parse_model_paths(args: argparse.Namespace, project: Path) -> OrderedDict[str, tuple[str, Path]]:
    models: OrderedDict[str, tuple[str, Path]] = OrderedDict()
    if args.model_spec:
        raw_specs = []
        for spec in args.model_spec:
            if "=" not in spec:
                raise ValueError(f"Invalid --model-spec {spec!r}; expected KEY=PATH")
            key, raw_path = spec.split("=", 1)
            raw_specs.append((key.strip(), raw_path.strip()))
    else:
        raw_specs = [(key, raw_path) for key, (_, raw_path) in DEFAULT_MODELS.items()]

    for key, raw_path in raw_specs:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = project / path
        if path.is_dir():
            path = path / "test_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        if key in models:
            raise ValueError(f"Duplicate model key: {key}")
        models[key] = (model_label(key), path.resolve())
    if len(models) < 2:
        raise RuntimeError("At least two models are required")
    if args.reference_model not in models:
        raise KeyError(f"Reference model {args.reference_model!r} is not among {list(models)}")
    return models


def load_aligned_predictions(
    models: OrderedDict[str, tuple[str, Path]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    loaded: dict[str, pd.DataFrame] = {}
    required = {"parent_asin", "label", "probability_high"}
    for key, (_, path) in models.items():
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
        frame["parent_asin"] = frame["parent_asin"].astype(str)
        if frame["parent_asin"].duplicated().any():
            raise RuntimeError(f"Duplicate parent_asin values in {path}")
        loaded[key] = frame.set_index("parent_asin", drop=False)

    first_key = next(iter(models))
    canonical_ids = loaded[first_key]["parent_asin"].tolist()
    canonical_set = set(canonical_ids)
    for key, frame in loaded.items():
        if set(frame.index) != canonical_set:
            missing = canonical_set - set(frame.index)
            extra = set(frame.index) - canonical_set
            raise RuntimeError(f"Sample mismatch for {key}: missing={len(missing)}, extra={len(extra)}")
        loaded[key] = frame.loc[canonical_ids].copy()

    labels = loaded[first_key]["label"].to_numpy(dtype=np.int64)
    for key, frame in loaded.items():
        candidate = frame["label"].to_numpy(dtype=np.int64)
        if not np.array_equal(candidate, labels):
            raise RuntimeError(f"Label mismatch for model {key}")
        if not np.isfinite(frame["probability_high"].to_numpy(dtype=float)).all():
            raise RuntimeError(f"Non-finite probabilities for model {key}")

    meta_columns = [column for column in ["parent_asin", "file_name", "rating_number", "label", "split"] if column in loaded[first_key].columns]
    metadata = loaded[first_key][meta_columns].reset_index(drop=True).copy()
    probabilities = {
        key: loaded[key]["probability_high"].to_numpy(dtype=np.float64)
        for key in models
    }
    predictions = {
        key: (probabilities[key] >= 0.5).astype(np.int64)
        for key in models
    }
    return metadata, probabilities, predictions


def metric_vector(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> np.ndarray:
    predictions = (probabilities >= threshold).astype(np.int64)
    return np.array(
        [
            accuracy_score(labels, predictions),
            precision_score(labels, predictions, zero_division=0),
            recall_score(labels, predictions, zero_division=0),
            f1_score(labels, predictions, zero_division=0),
            roc_auc_score(labels, probabilities),
            average_precision_score(labels, probabilities),
        ],
        dtype=np.float64,
    )


def confusion_counts(labels: np.ndarray, predictions: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)}


def stratified_bootstrap(
    labels: np.ndarray,
    probabilities: dict[str, np.ndarray],
    iterations: int,
    threshold: float,
    seed: int,
) -> tuple[list[str], np.ndarray]:
    if iterations < 100:
        raise ValueError("Use at least 100 bootstrap iterations")
    keys = list(probabilities)
    values = np.empty((iterations, len(keys), len(METRICS)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    for iteration in range(iterations):
        sampled = np.concatenate(
            (
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            )
        )
        sampled_labels = labels[sampled]
        for model_index, key in enumerate(keys):
            values[iteration, model_index] = metric_vector(
                sampled_labels, probabilities[key][sampled], threshold
            )
        if (iteration + 1) % 250 == 0 or iteration + 1 == iterations:
            print(f"Bootstrap: {iteration + 1:,}/{iterations:,}", flush=True)
    return keys, values


def percentile_bounds(values: np.ndarray, confidence: float) -> tuple[float, float]:
    if not 0 < confidence < 1:
        raise ValueError("--confidence-level must be between 0 and 1")
    alpha = 1 - confidence
    lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)


def style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#DDDDDF", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)


def plot_metric_intervals(
    interval_table: pd.DataFrame,
    labels: np.ndarray,
    model_order: list[str],
    model_labels: dict[str, str],
    output: Path,
) -> None:
    selected_metrics = ["accuracy", "f1", "roc_auc", "pr_auc"]
    titles = ["Accuracy", "F1", "ROC-AUC", "PR-AUC"]
    prevalence = float(labels.mean())
    majority_accuracy = float(max(prevalence, 1 - prevalence))
    all_positive_f1 = float(2 * prevalence / (1 + prevalence))
    baselines = [majority_accuracy, all_positive_f1, 0.5, prevalence]
    baseline_names = ["Majority-class", "Always-high", "Random ranking", "Positive prevalence"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    for metric, title, baseline, baseline_name, axis in zip(selected_metrics, titles, baselines, baseline_names, axes.ravel()):
        subset = interval_table[interval_table["metric"] == metric].set_index("model_key").loc[model_order]
        point = subset["point_estimate"].to_numpy()
        lower = subset["ci_lower"].to_numpy()
        upper = subset["ci_upper"].to_numpy()
        positions = np.arange(len(model_order))
        colors = [PALETTE[index % len(PALETTE)] for index in range(len(model_order))]
        axis.bar(positions, point, color=colors, edgecolor="white", linewidth=0.8)
        axis.errorbar(positions, point, yerr=np.vstack((point - lower, upper - point)), fmt="none", ecolor=TEXT, capsize=4, linewidth=1.2)
        axis.axhline(baseline, color=TEXT, linestyle="--", linewidth=1.0, alpha=0.75, label=f"{baseline_name}: {baseline:.3f}")
        axis.set_xticks(positions, labels=[model_labels[key] for key in model_order], rotation=22, ha="right")
        axis.set(title=f"{title} with Bootstrap CI", ylabel=title, ylim=(0, 1))
        axis.legend(frameon=False, fontsize=9)
        style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_roc_pr(
    labels: np.ndarray,
    probabilities: dict[str, np.ndarray],
    model_order: list[str],
    model_labels: dict[str, str],
    output: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.1))
    for index, key in enumerate(model_order):
        color = PALETTE[index % len(PALETTE)]
        false_positive, true_positive, _ = roc_curve(labels, probabilities[key])
        roc_auc = roc_auc_score(labels, probabilities[key])
        axes[0].plot(false_positive, true_positive, color=color, linewidth=1.9, label=f"{model_labels[key]} ({roc_auc:.3f})")
        precision, recall, _ = precision_recall_curve(labels, probabilities[key])
        pr_auc = average_precision_score(labels, probabilities[key])
        axes[1].plot(recall, precision, color=color, linewidth=1.9, label=f"{model_labels[key]} ({pr_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color=TEXT, linestyle="--", linewidth=1.0, label="Random ranking")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Unified ROC Curves", xlim=(0, 1), ylim=(0, 1))
    axes[1].axhline(float(labels.mean()), color=TEXT, linestyle="--", linewidth=1.0, label=f"Prevalence ({labels.mean():.3f})")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Unified Precision-Recall Curves", xlim=(0, 1), ylim=(0, 1))
    for axis in axes:
        axis.legend(frameon=False, fontsize=8)
        style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_disagreement(
    matrix: np.ndarray,
    model_order: list[str],
    model_labels: dict[str, str],
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(7.8, 6.5))
    image = axis.imshow(matrix, cmap="Greys", vmin=0, vmax=max(0.01, float(matrix.max())))
    for row in range(len(model_order)):
        for column in range(len(model_order)):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", fontsize=9)
    labels = [model_labels[key] for key in model_order]
    axis.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_title("Pairwise Prediction Disagreement", fontweight="bold")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Fraction of test samples")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_correctness_distribution(counts: np.ndarray, model_count: int, output: Path) -> None:
    values = np.arange(model_count + 1)
    frequencies = np.array([(counts == value).sum() for value in values])
    fig, axis = plt.subplots(figsize=(8.0, 4.8))
    bars = axis.bar(values, frequencies, color="#C69287", edgecolor="white")
    for bar, frequency in zip(bars, frequencies):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{frequency:,}", ha="center", va="bottom", fontsize=9)
    axis.set(xlabel="Number of models predicting the sample correctly", ylabel="Test samples", title="Cross-model Correctness Agreement", xticks=values)
    style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_error_grid(error_rows: pd.DataFrame, image_dir: Path, maximum: int, output: Path) -> None:
    if maximum <= 0 or error_rows.empty or "file_name" not in error_rows.columns:
        return
    half = max(1, maximum // 2)
    chosen = pd.concat(
        [
            error_rows[error_rows["reference_error_type"] == "FP"].head(half),
            error_rows[error_rows["reference_error_type"] == "FN"].head(half),
        ],
        ignore_index=True,
    ).head(maximum)
    if chosen.empty:
        return
    columns = 4
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12.5, 3.4 * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis in axes_array:
        axis.axis("off")
    for axis, (_, row) in zip(axes_array, chosen.iterrows()):
        path = image_dir / str(row["file_name"])
        try:
            with Image.open(path) as image:
                axis.imshow(image.convert("RGB"))
        except Exception:
            axis.text(0.5, 0.5, "Image unavailable", ha="center", va="center")
        rating = row.get("rating_number", "NA")
        axis.set_title(
            f"{row['reference_error_type']} | p={row['reference_probability']:.3f}\nrating_number={rating}",
            fontsize=9,
            color=TEXT,
        )
        axis.axis("off")
    fig.suptitle("Fusion Model High-confidence Test Errors", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def feature_error_summary(
    project: Path,
    agreement: pd.DataFrame,
    reference_key: str,
    output: Path,
) -> None:
    manifest_path = project / "data/processed/model_manifest.csv"
    if not manifest_path.exists():
        return
    manifest = pd.read_csv(manifest_path)
    manifest["parent_asin"] = manifest["parent_asin"].astype(str)
    feature_columns = [column for column in manifest.columns if column.startswith(("contrast_", "composition_", "distraction_"))]
    if not feature_columns:
        return
    merged = agreement[["parent_asin", "label", f"{reference_key}_prediction"]].merge(
        manifest[["parent_asin"] + feature_columns], on="parent_asin", how="left", validate="one_to_one"
    )
    label = merged["label"].to_numpy()
    prediction = merged[f"{reference_key}_prediction"].to_numpy()
    merged["outcome"] = np.select(
        [
            (label == 0) & (prediction == 0),
            (label == 0) & (prediction == 1),
            (label == 1) & (prediction == 0),
            (label == 1) & (prediction == 1),
        ],
        ["TN", "FP", "FN", "TP"],
        default="unknown",
    )
    rows = []
    for outcome in ["TN", "FP", "FN", "TP"]:
        subset = merged[merged["outcome"] == outcome]
        for feature in feature_columns:
            rows.append(
                {
                    "outcome": outcome,
                    "feature": feature,
                    "count": len(subset),
                    "mean": float(subset[feature].mean()),
                    "standard_deviation": float(subset[feature].std(ddof=1)),
                    "median": float(subset[feature].median()),
                }
            )
    pd.DataFrame(rows).to_csv(output / "fusion_error_ccd_summary.csv", index=False, encoding="utf-8-sig")

    values = merged[feature_columns].to_numpy(dtype=np.float64)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    std[std < 1e-12] = 1.0
    group_means = []
    for outcome in ["TN", "FP", "FN", "TP"]:
        group_values = merged.loc[merged["outcome"] == outcome, feature_columns].to_numpy(dtype=np.float64)
        group_means.append(np.nanmean((group_values - mean) / std, axis=0))
    group_means = np.vstack(group_means)
    limit = max(0.5, float(np.nanmax(np.abs(group_means))))
    fig, axis = plt.subplots(figsize=(15.5, 3.5))
    image = axis.imshow(group_means, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
    short_names = [name.replace("contrast_", "C:").replace("composition_", "P:").replace("distraction_", "D:") for name in feature_columns]
    axis.set_xticks(range(len(short_names)), labels=short_names, rotation=75, ha="right", fontsize=8)
    axis.set_yticks(range(4), labels=["TN", "FP", "FN", "TP"])
    axis.set_title("Standardized C-C-D Feature Means by Fusion Outcome", fontweight="bold")
    fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02, label="Test-set standardized mean")
    fig.tight_layout()
    fig.savefig(output / "fusion_error_ccd_heatmap.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    project = args.project.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else project / "outputs/bootstrap_error_analysis"
    output.mkdir(parents=True, exist_ok=True)
    models = parse_model_paths(args, project)
    model_labels = {key: label for key, (label, _) in models.items()}
    metadata, probabilities, predictions = load_aligned_predictions(models)
    labels = metadata["label"].to_numpy(dtype=np.int64)
    model_order = list(models)

    print("===== BOOTSTRAP AND UNIFIED ERROR ANALYSIS =====")
    print(f"Project: {project}")
    print(f"Test samples: {len(labels):,} (low={(labels == 0).sum():,}, high={(labels == 1).sum():,})")
    print(f"Models: {', '.join(model_order)}")
    print(f"Bootstrap: {args.bootstrap_iterations:,} paired stratified iterations")
    print("GPU used: NO")

    point_values = {
        key: metric_vector(labels, probabilities[key], args.threshold)
        for key in model_order
    }
    bootstrap_keys, bootstrap_values = stratified_bootstrap(
        labels, probabilities, args.bootstrap_iterations, args.threshold, args.seed
    )
    if bootstrap_keys != model_order:
        raise RuntimeError("Internal model order mismatch")

    interval_rows = []
    alpha_label = int(round(args.confidence_level * 100))
    for model_index, key in enumerate(model_order):
        counts = confusion_counts(labels, predictions[key])
        for metric_index, metric in enumerate(METRICS):
            lower, upper = percentile_bounds(bootstrap_values[:, model_index, metric_index], args.confidence_level)
            interval_rows.append(
                {
                    "model_key": key,
                    "model": model_labels[key],
                    "metric": metric,
                    "point_estimate": float(point_values[key][metric_index]),
                    "ci_level": args.confidence_level,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    **counts,
                }
            )
    interval_table = pd.DataFrame(interval_rows)
    interval_table.to_csv(output / "bootstrap_model_metrics.csv", index=False, encoding="utf-8-sig")

    reference_index = model_order.index(args.reference_model)
    difference_rows = []
    for other_index, other_key in enumerate(model_order):
        if other_key == args.reference_model:
            continue
        for metric_index, metric in enumerate(METRICS):
            samples = bootstrap_values[:, reference_index, metric_index] - bootstrap_values[:, other_index, metric_index]
            lower, upper = percentile_bounds(samples, args.confidence_level)
            point_difference = point_values[args.reference_model][metric_index] - point_values[other_key][metric_index]
            difference_rows.append(
                {
                    "reference_model_key": args.reference_model,
                    "reference_model": model_labels[args.reference_model],
                    "comparison_model_key": other_key,
                    "comparison_model": model_labels[other_key],
                    "metric": metric,
                    "point_difference": float(point_difference),
                    "ci_level": args.confidence_level,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "interval_excludes_zero": bool(lower > 0 or upper < 0),
                }
            )
    difference_table = pd.DataFrame(difference_rows)
    difference_table.to_csv(output / "bootstrap_paired_differences.csv", index=False, encoding="utf-8-sig")

    agreement = metadata.copy()
    correctness_columns = []
    for key in model_order:
        agreement[f"{key}_probability"] = probabilities[key]
        agreement[f"{key}_prediction"] = predictions[key]
        column = f"{key}_correct"
        agreement[column] = (predictions[key] == labels).astype(int)
        correctness_columns.append(column)
    agreement["correct_model_count"] = agreement[correctness_columns].sum(axis=1)
    agreement["all_models_correct"] = agreement["correct_model_count"] == len(model_order)
    agreement["all_models_wrong"] = agreement["correct_model_count"] == 0
    agreement.to_csv(output / "sample_level_prediction_agreement.csv", index=False, encoding="utf-8-sig")

    disagreement = np.zeros((len(model_order), len(model_order)), dtype=np.float64)
    disagreement_rows = []
    for row_index, row_key in enumerate(model_order):
        for column_index, column_key in enumerate(model_order):
            fraction = float(np.mean(predictions[row_key] != predictions[column_key]))
            disagreement[row_index, column_index] = fraction
            disagreement_rows.append({"model_a": row_key, "model_b": column_key, "disagreement_fraction": fraction})
    pd.DataFrame(disagreement_rows).to_csv(output / "pairwise_prediction_disagreement.csv", index=False, encoding="utf-8-sig")

    reference_probability = probabilities[args.reference_model]
    reference_prediction = predictions[args.reference_model]
    reference_error = reference_prediction != labels
    error_rows = agreement.loc[reference_error].copy()
    error_rows["reference_probability"] = reference_probability[reference_error]
    error_rows["reference_error_type"] = np.where(labels[reference_error] == 0, "FP", "FN")
    error_rows["reference_error_confidence"] = np.where(
        error_rows["reference_error_type"] == "FP",
        error_rows["reference_probability"],
        1 - error_rows["reference_probability"],
    )
    error_rows = error_rows.sort_values(["reference_error_type", "reference_error_confidence"], ascending=[True, False])
    error_rows.to_csv(output / "fusion_error_cases.csv", index=False, encoding="utf-8-sig")

    plot_metric_intervals(interval_table, labels, model_order, model_labels, output / "model_metrics_bootstrap_ci.png")
    plot_roc_pr(labels, probabilities, model_order, model_labels, output / "unified_roc_pr_curves.png")
    plot_disagreement(disagreement, model_order, model_labels, output / "pairwise_prediction_disagreement.png")
    plot_correctness_distribution(agreement["correct_model_count"].to_numpy(), len(model_order), output / "cross_model_correctness_agreement.png")
    make_error_grid(error_rows, project / "data/raw/images", args.max_error_images, output / "fusion_high_confidence_errors.png")
    feature_error_summary(project, agreement, args.reference_model, output)

    point_summary = {}
    for key in model_order:
        point_summary[key] = {
            metric: float(point_values[key][index]) for index, metric in enumerate(METRICS)
        } | confusion_counts(labels, predictions[key])
    analysis_summary = {
        "test_samples": len(labels),
        "low_samples": int((labels == 0).sum()),
        "high_samples": int((labels == 1).sum()),
        "positive_prevalence": float(labels.mean()),
        "decision_threshold": args.threshold,
        "bootstrap": {
            "method": "paired stratified percentile bootstrap",
            "iterations": args.bootstrap_iterations,
            "confidence_level": args.confidence_level,
            "seed": args.seed,
            "interpretation": "Conditional on the fitted models; does not include retraining/random-initialization uncertainty.",
        },
        "reference_model": args.reference_model,
        "model_prediction_files": {key: str(path) for key, (_, path) in models.items()},
        "point_metrics": point_summary,
        "agreement": {
            "all_models_correct": int(agreement["all_models_correct"].sum()),
            "all_models_wrong": int(agreement["all_models_wrong"].sum()),
            "reference_model_errors": int(reference_error.sum()),
        },
    }
    (output / "analysis_summary.json").write_text(json.dumps(analysis_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n===== {alpha_label}% BOOTSTRAP INTERVALS =====")
    for key in model_order:
        subset = interval_table[interval_table["model_key"] == key].set_index("metric")
        print(
            f"{key}: accuracy={subset.loc['accuracy', 'point_estimate']:.4f} "
            f"[{subset.loc['accuracy', 'ci_lower']:.4f}, {subset.loc['accuracy', 'ci_upper']:.4f}] | "
            f"f1={subset.loc['f1', 'point_estimate']:.4f} "
            f"[{subset.loc['f1', 'ci_lower']:.4f}, {subset.loc['f1', 'ci_upper']:.4f}] | "
            f"roc_auc={subset.loc['roc_auc', 'point_estimate']:.4f} "
            f"[{subset.loc['roc_auc', 'ci_lower']:.4f}, {subset.loc['roc_auc', 'ci_upper']:.4f}]"
        )
    print("\n===== PAIRED DIFFERENCES: REFERENCE MINUS BASELINE =====")
    for other_key in model_order:
        if other_key == args.reference_model:
            continue
        subset = difference_table[difference_table["comparison_model_key"] == other_key].set_index("metric")
        parts = []
        for metric in ["accuracy", "f1", "roc_auc", "pr_auc"]:
            row = subset.loc[metric]
            marker = "excludes 0" if bool(row["interval_excludes_zero"]) else "includes 0"
            parts.append(
                f"{metric}={row['point_difference']:+.4f} "
                f"[{row['ci_lower']:+.4f}, {row['ci_upper']:+.4f}] ({marker})"
            )
        print(f"{args.reference_model} - {other_key}: " + " | ".join(parts))
    print("\n===== AGREEMENT SUMMARY =====")
    print(f"All models correct: {int(agreement['all_models_correct'].sum()):,}")
    print(f"All models wrong: {int(agreement['all_models_wrong'].sum()):,}")
    print(f"Reference model errors: {int(reference_error.sum()):,}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
