# data_processing.py
import numpy as np
import pandas as pd
import json
import zipfile
import re

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')

import torch
from transformers import AutoTokenizer, AutoModel

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import TARGET_TAGS


# Data loading from zip file
def load_data_from_zip(data_path):
    data = []
    with zipfile.ZipFile(data_path, "r") as z:
        for filename in z.namelist():
            if filename.endswith(".json") or filename.endswith(".jsonl"):
                with z.open(filename) as f:
                    data.append(json.load(f))
    return data

# Load a single sample for inference
def load_single_sample(path):
    with open(path, "r") as f:
        data = json.load(f)

    text = data.get("prob_desc_description", "")
    code = data.get("source_code", "")
    tags = data.get("tags", [])

    return text, code, tags

# Filter tags to only include those in TARGET_TAGS
def filter_tags(tags, target_tags):
    return [t for t in tags if t in target_tags]



LATEX_PATTERN = r'\$\$?.*?\$\$?'
STOP_WORDS = set(stopwords.words('english'))

# Clean the description text by removing LaTeX, lowercasing, and removing stop words.
def clean_description(text):
    """
    Clean the description text by removing LaTeX, lowercasing, and removing stop words.
    """
    if not isinstance(text, str):
        return ""

    # get rid of LaTeX formulas, which can be very noisy and not useful for our task
    text = re.sub(LATEX_PATTERN, " ", text)

    # Lowercase
    text = text.lower()

    # Tokenisation and suppression stop words
    tokens = [
        token for token in text.split() if token not in STOP_WORDS
    ]

    return " ".join(tokens)


PYTHON_STOP_WORDS = {
    "def", "return", "if", "else", "elif", "for", "while", "import", "from",
    "as", "with", "try", "except", "class", "sys", "self", "in", "is", "not",
    "and", "or", "pass", "break", "continue", "lambda", "yield", "print",
    "input", "open", "range", "len", "int", "str", "float", "list", "dict", "set", "tuple", "True", "False", "None"
}

# Clean the code by removing Python keywords.
def clean_code(code_str):
    """
    Clean the code string by removing Python keywords and stop words."""
    if not isinstance(code_str, str):
        return ""

    # create regex pattern to match Python keywords and stop words
    # ('definition' for example is not a keyword and can be useful for our task, so we use word boundaries to avoid removing such words)
    pattern = r'\b(' + '|'.join(re.escape(word) for word in PYTHON_STOP_WORDS) + r')\b'

    # Remove keywords and stop words using regex
    cleaned_code = re.sub(pattern, ' ', code_str)
    # remove parentheses which can be very common in code and not useful for our task
    cleaned_code = cleaned_code.replace('(', ' ').replace(')', ' ')
    # remove extra whitespace
    return " ".join(cleaned_code.split())

# Binarize the multi-label tags into a multi-hot encoded matrix.
def binarize_labels(df, target_tags=TARGET_TAGS):
    """
    Convert list of tags into multi-hot encoded matrix.
    """
    mlb = MultiLabelBinarizer(classes=target_tags)
    y = mlb.fit_transform(df["tags"])
    return y, mlb


# Stratified split of the dataset into train and test sets, ensuring similar tag distribution in both.
def split_stratified_dataset(
    X,
    y,
    test_size = 0.2,
    random_state = 42
):
    """
    Split pre-separated X and y into train/test sets using StratifiedKFold.

    Args:
        X             : Feature dataframe (n_samples, n_features).
        y             : Target dataframe (n_samples, 8 labels).
        test_size     : Proportion of the dataset to use as test set.
        random_state  : Random seed for reproducibility.

    Returns:
        X_train, y_train, X_test, y_test
    """

    # Encode multi-label rows into a single stratification key
    #    e.g. [1, 0, 1, 0, ...] -> "1_0_1_0_..." so StratifiedKFold can use it
    strat_key: pd.Series = y.astype(str).agg("_".join, axis=1)

    n_splits: int = max(2, round(1 / test_size))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    indices = np.arange(len(X))
    train_index, test_index = next(skf.split(indices, strat_key))

    # No need to drop target columns — X and y are already separate
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    return X_train, y_train, X_test, y_test

# Load train/test splits from parquet files.
def load_splits(path):
    """
    Load train/test splits from parquet files.

    Args:
        path : Directory containing the parquet files.

    Returns:
        X_train, y_train, X_test, y_test
    """
    X_train = pd.read_parquet(path / "X_train.parquet")
    y_train = pd.read_parquet(path / "y_train.parquet")
    X_test  = pd.read_parquet(path / "X_test.parquet")
    y_test  = pd.read_parquet(path / "y_test.parquet")

    return X_train, y_train, X_test, y_test


# Transformer-based embedder for encoding text and code into dense vector representations.
class TransformerEmbedder:
    def __init__(self, model_name, max_length=256, device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts):
        embeddings = []
        for txt in texts:
            inputs = self.tokenizer(
                txt,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=self.max_length
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
            cls_embedding = outputs.last_hidden_state[:,0,:].squeeze().cpu().numpy()
            embeddings.append(cls_embedding)
        return np.array(embeddings)