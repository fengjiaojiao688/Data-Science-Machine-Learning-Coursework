r"""Train a from-scratch multimodal fusion model on images and 22 C-C-D features.

The image encoder and feature branch are initialized randomly. No pretrained
model, pretrained embedding, or external model weight is used.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train_image_cnn import (
    PALETTE,
    ConvBlock,
    build_transforms,
    metric_values,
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
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--augmentation", choices=["none", "basic"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--memory-fraction", type=float, default=0.10)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    columns = [
        column
        for column in data.columns
        if column.startswith(("contrast_", "composition_", "distraction_"))
    ]
    if len(columns) != 22:
        raise RuntimeError(f"Expected 22 C-C-D features, found {len(columns)}")
    return columns


class FusionDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        image_dir: Path,
        feature_columns: list[str],
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        self.rows = rows.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        raw = self.rows[feature_columns].to_numpy(dtype=np.float32)
        self.features = (raw - feature_mean) / feature_std

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        row = self.rows.iloc[index]
        with Image.open(self.image_dir / str(row["file_name"])) as image:
            image_tensor = self.transform(image)
        feature_tensor = torch.from_numpy(self.features[index])
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return image_tensor, feature_tensor, label, index


def make_loader(
    rows: pd.DataFrame,
    image_dir: Path,
    feature_columns: list[str],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    transform: transforms.Compose,
    batch_size: int,
    shuffle: bool,
    workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    dataset = FusionDataset(
        rows, image_dir, feature_columns, feature_mean, feature_std, transform
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        generator=generator,
    )


class ImageCCDFusionModel(nn.Module):
    """Late fusion of a convolutional representation and interpretable features."""

    def __init__(self, feature_count: int = 22, dropout: float = 0.30) -> None:
        super().__init__()
        self.image_encoder = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.image_pool = nn.AdaptiveAvgPool2d(1)
        self.ccd_encoder = nn.Sequential(
            nn.Linear(feature_count, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )
        self.fusion_classifier = nn.Sequential(
            nn.Linear(256 + 32, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor, ccd_features: torch.Tensor) -> torch.Tensor:
        image_representation = self.image_pool(self.image_encoder(images)).flatten(1)
        ccd_representation = self.ccd_encoder(ccd_features)
        fused = torch.cat((image_representation, ccd_representation), dim=1)
        return self.fusion_classifier(fused).squeeze(1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loss_sum = 0.0
    count = 0
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    for images, features, batch_labels, batch_indices in loader:
        images = images.to(device, non_blocking=True)
        features = features.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images, features)
            loss = criterion(logits, batch_labels)
        loss_sum += float(loss.item()) * len(batch_labels)
        count += len(batch_labels)
        labels.append(batch_labels.cpu().numpy())
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        indices.append(batch_indices.numpy())
    return loss_sum / count, np.concatenate(labels), np.concatenate(probabilities), np.concatenate(indices)


def estimate_macs(model: nn.Module, size: int, feature_count: int, device: torch.device) -> int:
    macs = 0
    handles = []

    def hook(module: nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            height, width = output.shape[-2:]
            kernel_height, kernel_width = module.kernel_size
            inputs_per_group = module.in_channels // module.groups
            macs += int(height * width * module.out_channels * inputs_per_group * kernel_height * kernel_width)
        elif isinstance(module, nn.Linear):
            macs += int(module.in_features * module.out_features)

    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            handles.append(layer.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(
            torch.zeros(1, 3, size, size, device=device),
            torch.zeros(1, feature_count, device=device),
        )
    model.train(was_training)
    for handle in handles:
        handle.remove()
    return macs


def plot_training(log: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(log["epoch"], log["train_loss"], color=PALETTE["rose"], label="Train loss")
    axes[0].plot(log["epoch"], log["validation_loss"], color=PALETTE["salmon"], label="Validation loss")
    axes[0].set(title="Fusion Model Loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[0].legend(frameon=False)
    style_axis(axes[0])
    axes[1].plot(log["epoch"], log["validation_f1"], color=PALETTE["gold"], label="Validation F1")
    axes[1].plot(log["epoch"], log["validation_roc_auc"], color=PALETTE["gray"], label="Validation ROC-AUC")
    axes[1].set(title="Fusion Validation Metrics", xlabel="Epoch", ylabel="Metric value", ylim=(0, 1))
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
    axis.set(xlabel="Predicted label", ylabel="True label", title="Image + C-C-D Fusion Confusion Matrix")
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
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Fusion Model ROC Curve", xlim=(0, 1), ylim=(0, 1))
    axis.legend(frameon=False, loc="lower right")
    style_axis(axis)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.epochs = 1
        args.image_size = min(args.image_size, 64)
        args.batch_size = min(args.batch_size, 32)
        args.num_workers = 0
        args.device = "cpu"
    set_reproducibility(args.seed)
    project = args.project.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else project / "outputs/image_ccd_fusion"
    output.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device, args.memory_fraction)
    use_amp = device.type == "cuda"

    manifest_path = project / "data/processed/model_manifest.csv"
    image_dir = project / "data/raw/images"
    data = pd.read_csv(manifest_path)
    if len(data) != 7_657:
        raise RuntimeError(f"Expected 7,657 frozen rows, found {len(data):,}")
    feature_columns = get_feature_columns(data)
    rows = {name: data[data["split"] == name].copy().reset_index(drop=True) for name in ["train", "validation", "test"]}
    if args.smoke_test:
        rows = {name: smoke_subset(frame) for name, frame in rows.items()}

    training_raw = rows["train"][feature_columns].to_numpy(dtype=np.float32)
    feature_mean = training_raw.mean(axis=0)
    feature_std = training_raw.std(axis=0)
    constant_features = feature_std < 1e-8
    feature_std[constant_features] = 1.0

    training_transform, evaluation_transform = build_transforms(args.image_size, args.augmentation)
    loaders = {
        "train": make_loader(rows["train"], image_dir, feature_columns, feature_mean, feature_std, training_transform, args.batch_size, True, args.num_workers, args.seed),
        "validation": make_loader(rows["validation"], image_dir, feature_columns, feature_mean, feature_std, evaluation_transform, args.batch_size, False, args.num_workers, args.seed),
        "test": make_loader(rows["test"], image_dir, feature_columns, feature_mean, feature_std, evaluation_transform, args.batch_size, False, args.num_workers, args.seed),
    }

    model = ImageCCDFusionModel(len(feature_columns), args.dropout).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    macs = estimate_macs(model, args.image_size, len(feature_columns), device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    print("===== IMAGE + C-C-D FUSION MODEL =====")
    print(f"Project: {project}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Per-process memory fraction: {args.memory_fraction:.2f}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"C-C-D features: {len(feature_columns)}")
    print(f"Augmentation: {args.augmentation}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Approximate MACs/sample: {macs:,}")
    print(f"Train/validation/test: {len(rows['train']):,}/{len(rows['validation']):,}/{len(rows['test']):,}")
    print("Pretrained parameters: NONE")
    if args.smoke_test:
        print("SMOKE TEST MODE: outputs are not official experimental results")

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict] = []
    start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        count = 0
        for images, features, labels, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images, features)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * len(labels)
            count += len(labels)
        train_loss = loss_sum / count
        validation_loss, validation_labels, validation_probabilities, _ = evaluate(model, loaders["validation"], criterion, device, use_amp)
        validation_metrics = metric_values(validation_labels, validation_probabilities)
        scheduler.step(validation_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_start
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_f1": validation_metrics["f1"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "learning_rate": current_lr,
            "epoch_seconds": epoch_seconds,
        })
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.5f} | val_loss={validation_loss:.5f} | "
            f"val_f1={validation_metrics['f1']:.4f} | val_auc={validation_metrics['roc_auc']:.4f} | "
            f"lr={current_lr:.2e} | time={epoch_seconds:.1f}s"
        )
        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    elapsed_seconds = time.perf_counter() - start_time
    if best_state is None:
        raise RuntimeError("No best model state was recorded")
    model.load_state_dict(best_state)
    validation_loss, validation_labels, validation_probabilities, _ = evaluate(model, loaders["validation"], criterion, device, use_amp)
    test_loss, test_labels, test_probabilities, test_indices = evaluate(model, loaders["test"], criterion, device, use_amp)
    validation_metrics = metric_values(validation_labels, validation_probabilities)
    test_metrics = metric_values(test_labels, test_probabilities)
    test_predictions = (test_probabilities >= 0.5).astype(int)
    peak_memory_mib = float(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else 0.0

    results = {
        "model": "image_ccd_fusion_model",
        "role": "structural fusion of raw-image and interpretable C-C-D representations",
        "pretrained_model_used": False,
        "architecture": "4-block CNN (256-D) + 22-64-32 C-C-D branch; late fusion 288-128-32-1",
        "parameter_count": parameter_count,
        "approximate_macs_per_sample": macs,
        "approximate_flops_per_sample": macs * 2,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "elapsed_seconds": elapsed_seconds,
        "peak_gpu_memory_mib": peak_memory_mib,
        "validation_loss": validation_loss,
        "test_loss": test_loss,
        "decision_threshold": 0.5,
        "smoke_test": args.smoke_test,
        "validation": validation_metrics,
        "test": test_metrics,
        "config": vars(args) | {"project": str(project), "output_dir": str(output), "device_resolved": str(device)},
        "data": {"train_rows": len(rows["train"]), "validation_rows": len(rows["validation"]), "test_rows": len(rows["test"]), "manifest": str(manifest_path), "seed": args.seed},
    }
    log = pd.DataFrame(history)
    log.to_csv(output / "training_log.csv", index=False, encoding="utf-8-sig")
    save_json(results, output / "metrics.json")
    save_json({
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }, output / "environment.json")
    torch.save({
        "model_state_dict": best_state,
        "architecture": results["architecture"],
        "feature_columns": feature_columns,
        "feature_mean": feature_mean,
        "feature_standard_deviation": feature_std,
        "decision_threshold": 0.5,
        "seed": args.seed,
        "pretrained_model_used": False,
    }, output / "best_model.pt")
    ordered_test_rows = rows["test"].iloc[test_indices].reset_index(drop=True)
    predictions = ordered_test_rows[["parent_asin", "file_name", "rating_number", "label", "split"]].copy()
    predictions["probability_high"] = test_probabilities
    predictions["prediction"] = test_predictions
    predictions.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (output / "architecture.txt").write_text(str(model) + "\n", encoding="utf-8")
    (output / "feature_columns.json").write_text(json.dumps(feature_columns, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_training(log, output / "training_curves.png")
    plot_confusion(test_labels.astype(int), test_predictions, output / "confusion_matrix.png")
    plot_roc(test_labels, test_probabilities, output / "roc_curve.png")

    print("\n===== IMAGE + C-C-D FUSION RESULT =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Approximate MACs/sample: {macs:,}")
    print(f"Elapsed: {elapsed_seconds:.2f} seconds")
    print(f"Peak GPU memory: {peak_memory_mib:.1f} MiB")
    print("Validation:", json.dumps(validation_metrics, ensure_ascii=False))
    print("Test:", json.dumps(test_metrics, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
