from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

from src.data_processing import load_splits
from src.models import BERTCodeModel, get_model
from src.utils import TARGET_TAGS, load_config, merge_configs


# Unified evaluation function for all models.
def evaluate(config_path):
    base_config = load_config("configs/base.yaml")
    model_config = load_config(config_path)

    config = merge_configs(base_config, model_config)
    model_name = config["model"]["name"]

    output_path = Path(config["output"]["results_dir"]) / model_name
    X_train_df, y_train, X_test_df, y_test = load_splits(Path(config["data"]["split_dir"]))

    column_to_use = config["data"]["column_to_use"]
    X_train = X_train_df[column_to_use]
    X_test = X_test_df[column_to_use]

    model = get_model(model_name)
    model.load(f"models/{model_name}.pkl")

    y_pred = model.predict(X_test)

    results = eval_metrics(y_test, y_pred, output_path)


# Separate evaluation function for BERT-based model since it has separate text and code inputs.
def evaluate_bert(config_path):
    base_config = load_config("configs/base.yaml")
    model_config = load_config(config_path)

    config = merge_configs(base_config, model_config)
    model_name = config["model"]["name"]
    X_train_df, y_train, X_test_df, y_test = load_splits(Path(config["data"]["split_dir"]))

    text_column = config["data"]["text_column"]
    code_column = config["data"]["code_column"]

    X_train_text = X_train_df[text_column]
    X_train_code = X_train_df[code_column]

    X_test_text = X_test_df[text_column]
    X_test_code = X_test_df[code_column]

    model = BERTCodeModel(config=config)
    model.load(f"models/{model_name}.pkl")

    y_pred = model.predict(X_test_text, X_test_code)

    results = eval_metrics(y_test, y_pred, output_path=Path(config["output"]["results_dir"]) / model_name)


# Helper function to generate metrics and plots, and save them to the output directory.
def generate_metrics_and_plots(
    metrics_df,
    y_true,
    y_pred,
    output_path,
):
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Save classification report
    with open(output_path / "classification_report.txt", "w") as f:
        f.write(
            classification_report(
                y_true,
                y_pred,
                target_names=TARGET_TAGS,
                zero_division=0,
            ) # type: ignore
        )
        
    # 2. Metrics plot
    metrics_df = metrics_df.sort_values("f1", ascending=False)
    x = np.arange(len(metrics_df))

    fig, ax = plt.subplots(figsize=(12, 6))

    width = 0.3
    rects1 = ax.bar(x - width, metrics_df["precision"], width, label="Precision")
    rects2 = ax.bar(x, metrics_df["recall"], width, label="Recall")
    rects3 = ax.bar(x + width, metrics_df["f1"], width, label="F1")

    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width()/2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Scores")
    ax.set_title("Precision / Recall / F1 per class")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["label"], rotation=45)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.5, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_path / "metrics_per_label.png", dpi=300)
    plt.close()

    # 3. Support plot
    plt.figure(figsize=(10, 5))
    bars = plt.bar(metrics_df["label"], metrics_df["support"])

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval,
            int(yval), # type: ignore
            ha="center",
            va="bottom",
        )

    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Support")
    plt.title("Support per label")
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / "support_per_label.png", dpi=300)
    plt.close()

    print(f"[INFO] Metrics saved in {output_path}")


# Evaluation function that calculates precision, recall, F1, and saves the classification report and plots.
def eval_metrics(
    y_true,
    y_pred,
    output_path: Path,
):
    """
    Unified evaluation function for all models.
    Works with:
    - pandas DataFrame
    - numpy arrays
    - torch tensors (after .cpu().numpy())
    """

    # Calculate metrics
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    report = classification_report(y_true, y_pred, target_names=TARGET_TAGS, output_dict=True, zero_division=0,)

    support = [report[label]["support"] for label in TARGET_TAGS] # type: ignore

    metrics_df = pd.DataFrame({
        "label": TARGET_TAGS,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })

    # Global metrics (macro/micro F1)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    micro_f1 = f1_score(y_true, y_pred, average="micro")

    print(f"\n[RESULTS]")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Micro F1: {micro_f1:.4f}")

    # Save metrics and plots
    generate_metrics_and_plots(metrics_df, y_true, y_pred, output_path)

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
    }