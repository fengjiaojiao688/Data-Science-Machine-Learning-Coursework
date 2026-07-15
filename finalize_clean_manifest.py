r"""Finalize the clean modeling manifest after A-C-D feature extraction.

Reads E:\deep_learning_formal by default, excludes failed and extreme masks,
then deterministically rewrites model_manifest.csv and all split files.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


PROJECT = Path(r"E:\deep_learning_formal") if os.name == "nt" else Path("/root/深度学习")
SEED = 42
COLORS = ["#EFBC91", "#E79A90", "#DDDDDF"]


def atomic_csv(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def stratified_split(labels: pd.Series) -> pd.Series:
    rng = np.random.default_rng(SEED)
    result = pd.Series(index=labels.index, dtype="object")
    for label in sorted(labels.unique()):
        indices = labels.index[labels == label].to_numpy(copy=True)
        rng.shuffle(indices)
        test_count = round(len(indices) * 0.15)
        validation_count = round(len(indices) * 0.15)
        result.loc[indices[:test_count]] = "test"
        result.loc[indices[test_count : test_count + validation_count]] = "validation"
        result.loc[indices[test_count + validation_count :]] = "train"
    return result


def configure_font() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    selected = next(
        (name for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"] if name in installed),
        "DejaVu Sans",
    )
    plt.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def label_figure(model: pd.DataFrame, output: Path) -> None:
    configure_font()
    counts = model["label"].value_counts().reindex([0, 1])
    fig, axis = plt.subplots(figsize=(7.2, 5.0))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.80, bottom=0.32)
    bars = axis.bar(
        ["低关注度\n(rating≤2)", "高关注度\n(rating≥9)"],
        counts.values,
        color=COLORS[:2],
        width=0.58,
    )
    axis.set_title("正式建模样本的标签分布", fontsize=15, fontweight="bold", pad=14)
    axis.set_ylabel("样本数")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color=COLORS[2], linewidth=0.8)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, counts.values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 30,
            f"{value:,}",
            ha="center",
            fontweight="bold",
        )
    fig.text(
        0.5,
        0.045,
        "注：排除中间关注度及异常主体掩膜样本；固定随机种子=42。",
        ha="center",
        fontsize=9.5,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    processed = PROJECT / "data/processed"
    metadata = pd.read_csv(processed / "formal_metadata.csv")
    features = pd.read_csv(processed / "formal_acd_features.csv")

    errors = features["feature_error"].fillna("") != ""
    reviews = features["mask_quality"] == "review"
    clean_features = features[(~errors) & (~reviews) & (features["mask_quality"] == "ok")].copy()
    merged = metadata.merge(
        clean_features,
        on=["parent_asin", "file_name"],
        how="inner",
        validate="one_to_one",
    )
    q30, q70 = metadata["rating_number"].quantile([0.30, 0.70]).tolist()
    merged["label"] = np.select(
        [merged["rating_number"] <= q30, merged["rating_number"] >= q70],
        [0, 1],
        default=-1,
    ).astype(int)
    model = merged[merged["label"].isin([0, 1])].copy().reset_index(drop=True)
    model["split"] = stratified_split(model["label"])
    model["log_rating_number"] = np.log1p(model["rating_number"].astype(float))

    atomic_csv(model, processed / "model_manifest.csv")
    for split_name in ["train", "validation", "test"]:
        atomic_csv(
            model[model["split"] == split_name],
            processed / "splits" / f"{split_name}.csv",
        )

    summary = pd.DataFrame(
        [
            ("raw_metadata_rows", len(metadata)),
            ("feature_extraction_error_rows", int(errors.sum())),
            ("extreme_mask_review_rows", int(reviews.sum())),
            ("clean_feature_rows", len(clean_features)),
            ("q30_threshold", q30),
            ("q70_threshold", q70),
            ("model_rows", len(model)),
            ("low_attention_rows", int((model["label"] == 0).sum())),
            ("high_attention_rows", int((model["label"] == 1).sum())),
            ("train_rows", int((model["split"] == "train").sum())),
            ("validation_rows", int((model["split"] == "validation").sum())),
            ("test_rows", int((model["split"] == "test").sum())),
            ("seed", SEED),
        ],
        columns=["item", "value"],
    )
    atomic_csv(summary, processed / "preprocessing_summary.csv")
    label_figure(model, PROJECT / "outputs/figures/figure_3_4_formal_label_distribution.png")

    print("===== CLEAN MANIFEST RESULT =====")
    print(model.groupby(["split", "label"]).size().to_string())
    print(f"Model rows: {len(model):,}")
    print(f"Excluded extraction errors: {int(errors.sum()):,}")
    print(f"Excluded extreme masks: {int(reviews.sum()):,}")
    print(f"Manifest: {processed / 'model_manifest.csv'}")


if __name__ == "__main__":
    main()
