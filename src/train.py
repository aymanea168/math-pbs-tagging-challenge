from pathlib import Path

from src.models import BERTCodeModel, get_model
from src.data_processing import load_splits
from src.utils import load_config, merge_configs


# Unified training function for all models, except BERT.
def train(config_path):
    base_config = load_config("configs/base.yaml")
    model_config = load_config(config_path)

    config = merge_configs(base_config, model_config)
    X_train_df, y_train, X_test_df, y_test = load_splits(Path(config["data"]["split_dir"]))

    column_to_use = config["data"]["column_to_use"]
    X_train = X_train_df[column_to_use]
    X_test = X_test_df[column_to_use]

    model = get_model(model_name=config["model"]["name"], config=config)
    model.train(X_train, y_train)

    model.save(f"{config['output']['model_dir']}/{config['model']['name']}.pkl")

    print(f"Model {config['model']['name']} trained and saved to {config['output']['model_dir']}/{config['model']['name']}.pkl")

# Separate training function for BERT-based model since it has separate text and code inputs.
def train_bert(config_path):
    base_config = load_config("configs/base.yaml")
    model_config = load_config(config_path)

    config = merge_configs(base_config, model_config)
    X_train_df, y_train, X_test_df, y_test = load_splits(Path(config["data"]["split_dir"]))

    text_column = config["data"]["text_column"]
    code_column = config["data"]["code_column"]

    X_train_text = X_train_df[text_column]
    X_train_code = X_train_df[code_column]
    X_test_text = X_test_df[text_column]
    X_test_code = X_test_df[code_column]

    model = BERTCodeModel(config=config)
    model.train(X_train_text, X_train_code, y_train)

    model.save(f"{config['output']['model_dir']}/{config['model']['name']}.pkl")

    print(f"Model {config['model']['name']} trained and saved to {config['output']['model_dir']}/{config['model']['name']}.pkl")