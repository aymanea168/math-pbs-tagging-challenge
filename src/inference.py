from pathlib import Path

from src.data_processing import clean_code, clean_description, filter_tags, load_single_sample
from src.models import get_model, BERTCodeModel
from src.utils import TARGET_TAGS, load_config, merge_configs


# Unified prediction function for all models.
def _print_prediction(pred_labels, true_labels):
    pred_set = set(pred_labels)
    true_set = set(true_labels)

    print("\n===== PREDICTION =====")
    print(f"Predicted: {pred_labels}")
    print(f"True     : {true_labels}")

    if pred_set == true_set:
        print("✅ EXACT MATCH")
    elif len(pred_set & true_set) > 0:
        print("🟡 PARTIAL MATCH")
    else:
        print("❌ WRONG")


# Prediction function for non-BERT models.
def predict(config_path, sample_path: Path):
    base_config = load_config("configs/base.yaml")
    model_config = load_config(config_path)

    config = merge_configs(base_config, model_config)
    model_name = config["model"]["name"]
    # Load model
    model = get_model(model_name)
    model.load(f"models/{model_name}.pkl")

    # Load sample
    text, code, true_tags = load_single_sample(sample_path)

    # Preprocess the data here
    text = clean_description(text)
    code = clean_code(code)
    full_input = text + " " + code  # For TF-IDF / LGBM we can combine text and code, for BERT we will keep them separate
    true_tags = filter_tags(true_tags, TARGET_TAGS)


    # Predict
    y_pred = model.predict([full_input])  # TF-IDF / LGBM

    y_pred = y_pred[0]

    label_names = TARGET_TAGS

    pred_labels = [label_names[i] for i, v in enumerate(y_pred) if v == 1]

    _print_prediction(pred_labels, true_tags)


# Prediction function for BERT-based model since it has separate text and code inputs.
def predict_bert(config_path, sample_path):
    base_config = load_config("configs/base.yaml")
    model_config = load_config(config_path)

    config = merge_configs(base_config, model_config)

    model_name = config["model"]["name"]

    # Load sample
    text, code, true_tags = load_single_sample(Path(sample_path))

    true_tags = filter_tags(true_tags, TARGET_TAGS)

    text_column = config["data"]["text_column"]
    code_column = config["data"]["code_column"]

    # Load model
    model = BERTCodeModel(config=config)
    model.load(f"models/{model_name}.pkl")

    # Predict
    y_pred = model.predict([text], [code])[0]

    label_names = TARGET_TAGS
    pred_labels = [label_names[i] for i, v in enumerate(y_pred) if v == 1]

    _print_prediction(pred_labels, true_tags)