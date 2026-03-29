import argparse
from pathlib import Path
from src.train import train, train_bert
from src.evaluate import evaluate, evaluate_bert
from src.inference import predict, predict_bert
from src.utils import load_config, merge_configs

import warnings
warnings.filterwarnings("ignore", category=UserWarning)


# Unified main function to handle training, evaluation, and prediction based on command-line arguments.
def main():
    parser = argparse.ArgumentParser(description="ML Pipeline CLI")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to model config file",
    )

    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--predict", type=str, help="Path to sample JSON")

    args = parser.parse_args()

    # =====================
    # Load config
    # =====================
    base_config = load_config("configs/base.yaml")
    model_config = load_config(args.config)
    config = merge_configs(base_config, model_config)

    model_name = config["model"]["name"]

    # =====================
    # TRAIN
    # =====================
    if args.train:
        print(f"[INFO] Training model: {model_name} on training set")

        if "bert" in model_name:
            train_bert(args.config)
        else:
            train(args.config)

    # =====================
    # EVALUATE
    # =====================
    elif args.evaluate:
        print(f"[INFO] Evaluating model: {model_name} on test set")

        if "bert" in model_name:
            evaluate_bert(args.config)
        else:
            evaluate(args.config)

    # =====================
    # PREDICT
    # =====================
    elif args.predict:
        print(f"[INFO] Predicting with model: {model_name} on sample")

        sample_path = Path(args.predict)

        if "bert" in model_name:
            predict_bert(args.config, sample_path)
        else:
            predict(args.config, sample_path)

    else:
        print("Please specify one of: --train, --evaluate, or --predict")


# =====================
# ENTRY POINT
# =====================
if __name__ == "__main__":
    main()