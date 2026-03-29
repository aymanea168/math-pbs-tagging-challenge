import joblib
import numpy as np
from sklearn.calibration import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain
from lightgbm import LGBMClassifier

from src.data_processing import TransformerEmbedder


# BERT transformer imported differently
def get_model(model_name, config={}):
    if model_name == "tfidf_lr":
        return TfidfLRModel(config=config)
    elif model_name == "tfidf_svm":
        return TfidfSVMModel(config=config)
    # elif model_name == "bert_code":
    #     return BERTCodeModel(config=config)
    elif model_name == "lgbm_chain":
        return LGBMChainModel(config=config)
    elif model_name == "random":
        return RandomModel()
    else:
        raise ValueError(f"Unknown model: {model_name}")


# Simple random model that predicts 1-3 random tags for each sample, used as a sanity check.
class RandomModel:
    def __init__(self, n_classes=8):
        self.n_classes = n_classes

    def train(self, X_train, y_train):
        pass  # nothing to learn

    def predict(self, X):
        n_samples = len(X)
        y_pred = np.zeros((n_samples, self.n_classes))

        for i in range(n_samples):
            k = np.random.randint(1, 3)
            labels = np.random.choice(self.n_classes, k, replace=False)
            y_pred[i, labels] = 1

        return y_pred

    def save(self, path):
        joblib.dump(self.n_classes, path)

    def load(self, path):
        self.n_classes = joblib.load(path)


# TF-IDF + Logistic Regression model for multi-label classification.
class TfidfLRModel:
    def __init__(self, config={}):
        tfidf_cfg = config.get("tfidf", {})
        train_cfg = config.get("training", {})

        self.vectorizer = TfidfVectorizer(
            max_features=tfidf_cfg.get("max_features", 20000),
            ngram_range=tuple(tfidf_cfg.get("ngram_range", (1, 1)))
            
        )

        self.model = OneVsRestClassifier(
            LogisticRegression(
                max_iter=train_cfg.get("max_iter", 1000)
            )
        )

    def train(self, X_train, y_train):
        X_train_vec = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_train_vec, y_train)

    def predict(self, X):
        X_vec = self.vectorizer.transform(X)
        return self.model.predict(X_vec)

    def save(self, path):
        joblib.dump({
            "vectorizer": self.vectorizer,
            "model": self.model
        }, path)

    def load(self, path):
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.model = data["model"]


# TF-IDF + SVM model for multi-label classification.
class TfidfSVMModel:
    def __init__(self, config={}):
        tfidf_cfg = config.get("tfidf", {})
        train_cfg = config.get("training", {})

        self.vectorizer = TfidfVectorizer(
            max_features=tfidf_cfg.get("max_features", 20000),
            ngram_range=tuple(tfidf_cfg.get("ngram_range", (1, 1)))
            
        )

        self.model = OneVsRestClassifier(
                LinearSVC(max_iter=train_cfg.get("max_iter", 1000))
        )

    def train(self, X_train, y_train):
        X_train_vec = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_train_vec, y_train)

    def predict(self, X):
        X_vec = self.vectorizer.transform(X)
        return self.model.predict(X_vec)

    def save(self, path):
        joblib.dump({
            "vectorizer": self.vectorizer,
            "model": self.model
        }, path)

    def load(self, path):
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.model = data["model"]


# BERT transformer-based model that encodes text and code separately and concatenates their embeddings for classification.
class BERTCodeModel:
    def __init__(self, config):
        self.code_embedder = TransformerEmbedder(config["code_model"])
        self.text_embedder = TransformerEmbedder(config["text_model"])
        self.model = OneVsRestClassifier(
            LogisticRegression(max_iter=config.get("max_iter", 1000))
        )

    def train(self, X_text, X_code, y):
        text_emb = self.text_embedder.encode(X_text)
        code_emb = self.code_embedder.encode(X_code)

        # Concatenate text and code embeddings
        X_combined = np.hstack([text_emb, code_emb])
        self.model.fit(X_combined, y)

    def predict(self, X_text, X_code):
        text_emb = self.text_embedder.encode(X_text)
        code_emb = self.code_embedder.encode(X_code)
        X_combined = np.hstack([text_emb, code_emb])
        return self.model.predict(X_combined)

    def save(self, path):
        joblib.dump({
            "model": self.model
        }, path)

    def load(self, path):
        data = joblib.load(path)
        self.model = data["model"]


# TF-IDF + LightGBM Classifier Chain model for multi-label classification.
class LGBMChainModel:
    def __init__(self, config):
        tfidf_cfg = config.get("tfidf", {})
        chain_cfg = config.get("chain", {})

        self.max_features = tfidf_cfg.get("max_features", 10000)
        self.ngram_range = tuple(tfidf_cfg.get("ngram_range", (1, 2)))

        self.n_estimators = chain_cfg.get("n_estimators", 10)
        self.threshold = chain_cfg.get("threshold", 0.5)

        self.tfidf = TfidfVectorizer(
            max_features=self.max_features,
            stop_words="english",
            ngram_range=self.ngram_range,
        )

        self.chains = []

    def train(self, X_train, y_train):
        X_vec = self.tfidf.fit_transform(X_train)

        self.chains = []

        print(f"Training {self.n_estimators} classifier chains...")

        for i in range(self.n_estimators):
            lgbm = LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                class_weight="balanced",
                random_state=42 + i,
                n_jobs=-1,
                verbose=-1,
            )

            chain = ClassifierChain(lgbm, order="random", random_state=i) # type: ignore
            chain.fit(X_vec, y_train)

            self.chains.append(chain)
            print(f" => Chain number {i + 1}/{self.n_estimators} trained.")

    def predict_proba(self, X_text):
        X_vec = self.tfidf.transform(X_text)

        probs_sum = None

        for chain in self.chains:
            probs = chain.predict_proba(X_vec)
            probs_sum = probs if probs_sum is None else probs_sum + probs

        return probs_sum / len(self.chains) # type: ignore

    def predict(self, X_text):
        probs = self.predict_proba(X_text)
        return (probs >= self.threshold).astype(int)

    def save(self, path):
        joblib.dump({
            "tfidf": self.tfidf,
            "chains": self.chains,
            "threshold": self.threshold
        }, path)

    def load(self, path):
        data = joblib.load(path)
        self.tfidf = data["tfidf"]
        self.chains = data["chains"]
        self.threshold = data["threshold"]