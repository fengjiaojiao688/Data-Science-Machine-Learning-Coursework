r"""PyTorch logistic-regression baseline on the 22 C-C-D image features.

This is a linear comparison baseline, not the required deep-learning model.
No pretrained model or pretrained parameter is used.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PALETTE = {
    "gray": "#979998",
    "peach": "#EFBC91",
    "light_gray": "#DDDDDF",
    "rose": "#C69287",
    "gold": "#E4CD87",
    "salmon": "#E79A90",
    "cream": "#FAE5B8",
    "text": "#4B4B4B",
}


def parse_args() -> argparse.Namespace:
    default_project = (
        Path(r"E:\deep_learning_formal")
        if os.name == "nt"
        else Path("/root/深度学习")
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=default_project)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    return parser.parse_args()


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


class TorchLogisticRegression(nn.Module):
    """A single affine transformation producing one binary logit."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(1)


def feature_columns(data: pd.DataFrame) -> list[str]:
    columns = [
        column
        for column in data.columns
        if column.startswith(("contrast_", "composition_", "distraction_"))
    ]
    if len(columns) != 22:
        raise RuntimeError(f"Expected 22 C-C-D feature columns, found {len(columns)}")
    return columns


def split_arrays(
    data: pd.DataFrame,
    columns: list[str],
    split: str,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    subset = data[data["split"] == split].copy().reset_index(drop=True)
    features = subset[columns].to_numpy(dtype=np.float32)
    features = (features - mean) / standard_deviation
    labels = subset["label"].to_numpy(dtype=np.float32)
    return features, labels, subset


def make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        pin_memory=False,
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(features)
    probabilities: list[np.ndarray] = []
    for start in range(0, len(tensor), batch_size):
        logits = model(tensor[start : start + batch_size].to(device))
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
    }


def mean_loss(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(features).to(device))
        loss = criterion(logits, torch.from_numpy(labels).to(device))
    return float(loss.item())


def save_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(color=PALETTE["light_gray"], linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)


def plot_training(log: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(log["epoch"], log["train_loss"], color=PALETTE["rose"], label="Train loss")
    axes[0].plot(log["epoch"], log["validation_loss"], color=PALETTE["salmon"], label="Validation loss")
    axes[0].set(title="Logistic Regression Loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[0].legend(frameon=False)
    style_axis(axes[0])

    axes[1].plot(log["epoch"], log["validation_f1"], color=PALETTE["gold"], label="Validation F1")
    axes[1].plot(log["epoch"], log["validation_roc_auc"], color=PALETTE["gray"], label="Validation ROC-AUC")
    axes[1].set(title="Validation Metrics", xlabel="Epoch", ylabel="Metric value", ylim=(0, 1))
    axes[1].legend(frameon=False)
    style_axis(axes[1])
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion(labels: np.ndarray, predictions: np.ndarray, output: Path) -> None:
    matrix = confusion_matrix(labels, predictions)
    fig, axis = plt.subplots(figsize=(5.3, 4.8))
    image = axis.imshow(matrix, cmap="Greys")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", fontsize=15, fontweight="bold")
    axis.set_xticks([0, 1], labels=["Low", "High"])
    axis.set_yticks([0, 1], labels=["Low", "High"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Logistic Regression Confusion Matrix", fontweight="bold")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_roc(labels: np.ndarray, probabilities: np.ndarray, output: Path) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    auc = roc_auc_score(labels, probabilities)
    fig, axis = plt.subplots(figsize=(5.5, 5.0))
    axis.plot(false_positive_rate, true_positive_rate, color=PALETTE["salmon"], linewidth=2.2, label=f"ROC-AUC = {auc:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["gray"], linewidth=1.2, label="Random baseline")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Logistic Regression ROC Curve", xlim=(0, 1), ylim=(0, 1))
    axis.legend(frameon=False, loc="lower right")
    style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_coefficients(coefficients: pd.DataFrame, output: Path) -> None:
    ordered = coefficients.sort_values("coefficient")
    colors = [PALETTE["peach"] if value < 0 else PALETTE["salmon"] for value in ordered["coefficient"]]
    fig, axis = plt.subplots(figsize=(8.5, 7.0))
    axis.barh(ordered["feature"], ordered["coefficient"], color=colors)
    axis.axvline(0, color=PALETTE["text"], linewidth=1.0)
    axis.set(title="Standardized Logistic Coefficients", xlabel="Coefficient (log-odds scale)")
    style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)
    project = args.project.expanduser().resolve()
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else project / "outputs/logistic_regression"
    )
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    manifest_path = project / "data/processed/model_manifest.csv"
    data = pd.read_csv(manifest_path)
    columns = feature_columns(data)
    if len(data) != 7_657:
        raise RuntimeError(f"Expected frozen manifest with 7,657 rows, found {len(data):,}")

    train_raw = data[data["split"] == "train"][columns].to_numpy(dtype=np.float32)
    mean = train_raw.mean(axis=0)
    standard_deviation = train_raw.std(axis=0, ddof=0)
    constant_columns = standard_deviation < 1e-12
    standard_deviation[constant_columns] = 1.0

    x_train, y_train, train_rows = split_arrays(data, columns, "train", mean, standard_deviation)
    x_validation, y_validation, validation_rows = split_arrays(data, columns, "validation", mean, standard_deviation)
    x_test, y_test, test_rows = split_arrays(data, columns, "test", mean, standard_deviation)

    loader = make_loader(
        x_train,
        y_train,
        args.batch_size,
        True,
        args.seed,
        args.num_workers,
    )
    model = TorchLogisticRegression(len(columns)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    print("===== PYTORCH LOGISTIC REGRESSION =====")
    print(f"Project: {project}")
    print(f"Device: {device}")
    print(f"Features: {len(columns)}")
    print(f"Train/validation/test: {len(y_train):,}/{len(y_validation):,}/{len(y_test):,}")
    print("Pretrained parameters: NONE")

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict] = []
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_labels)
            train_count += len(batch_labels)

        train_loss = train_loss_sum / train_count
        validation_loss = mean_loss(model, x_validation, y_validation, criterion, device)
        validation_probabilities = predict(model, x_validation, device)
        validation_metrics = binary_metrics(y_validation, validation_probabilities)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_f1": validation_metrics["f1"],
                "validation_roc_auc": validation_metrics["roc_auc"],
            }
        )

        improved = validation_loss < best_loss - 1e-6
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.5f} | "
                f"val_loss={validation_loss:.5f} | val_f1={validation_metrics['f1']:.4f} | "
                f"val_auc={validation_metrics['roc_auc']:.4f}"
            )
        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    elapsed_seconds = time.perf_counter() - start_time
    if best_state is None:
        raise RuntimeError("No best model state was recorded")
    model.load_state_dict(best_state)

    validation_probabilities = predict(model, x_validation, device)
    test_probabilities = predict(model, x_test, device)
    validation_metrics = binary_metrics(y_validation, validation_probabilities)
    test_metrics = binary_metrics(y_test, test_probabilities)
    test_predictions = (test_probabilities >= 0.5).astype(int)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    results = {
        "model": "pytorch_logistic_regression",
        "role": "linear C-C-D feature baseline",
        "pretrained_model_used": False,
        "feature_count": len(columns),
        "parameter_count": parameter_count,
        "approximate_macs_per_sample": len(columns),
        "time_complexity": "O(d) per sample, d=22",
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "elapsed_seconds": elapsed_seconds,
        "decision_threshold": 0.5,
        "validation": validation_metrics,
        "test": test_metrics,
        "config": vars(args) | {"project": str(project), "output_dir": str(output), "device_resolved": str(device)},
        "data": {
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "test_rows": len(test_rows),
            "manifest": str(manifest_path),
            "seed": args.seed,
        },
    }

    log = pd.DataFrame(history)
    log.to_csv(output / "training_log.csv", index=False, encoding="utf-8-sig")
    save_json(results, output / "metrics.json")
    save_json(
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "device": str(device),
        },
        output / "environment.json",
    )
    torch.save(
        {
            "model_state_dict": best_state,
            "feature_columns": columns,
            "scaler_mean": mean,
            "scaler_standard_deviation": standard_deviation,
            "constant_feature_columns": [columns[index] for index in np.where(constant_columns)[0]],
            "decision_threshold": 0.5,
            "seed": args.seed,
        },
        output / "best_model.pt",
    )

    predictions = test_rows[["parent_asin", "file_name", "rating_number", "label", "split"]].copy()
    predictions["probability_high"] = test_probabilities
    predictions["prediction"] = test_predictions
    predictions.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")

    weights = model.linear.weight.detach().cpu().numpy().reshape(-1)
    coefficients = pd.DataFrame({"feature": columns, "coefficient": weights})
    coefficients["absolute_coefficient"] = coefficients["coefficient"].abs()
    coefficients.sort_values("absolute_coefficient", ascending=False).to_csv(
        output / "standardized_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_training(log, output / "training_curves.png")
    plot_confusion(y_test.astype(int), test_predictions, output / "confusion_matrix.png")
    plot_roc(y_test, test_probabilities, output / "roc_curve.png")
    plot_coefficients(coefficients, output / "standardized_coefficients.png")

    print("\n===== LOGISTIC REGRESSION RESULT =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Parameters: {parameter_count}")
    print(f"Elapsed: {elapsed_seconds:.2f} seconds")
    print("Validation:", json.dumps(validation_metrics, ensure_ascii=False))
    print("Test:", json.dumps(test_metrics, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
