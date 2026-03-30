# Multilabel Classification of Algorithmic Problems

This project focuses on **classifying competitive programming problems** into predefined tags using multiple machine learning approaches, ranging from classical models to transformer-based architectures.

The goal is to predict tags such as:
[math, graphs, strings, number theory, trees, geometry, games, probabilities] from:
- problem descriptions (text)
- source code (optional, for multimodal models)

---

# 🚀 Project Overview

We implement and benchmark several approaches:

### 🟢 Classical models
- Random Classifier
- TF-IDF + Logistic Regression
- TF-IDF + SVM
- TF-IDF + LightGBM (Classifier Chains ensemble)

### 🔵 Multimodal models
- Hybrid BERT + CodeBERT

---

# 🏗️ Project Structure
. \
├── configs/ # YAML configs (model settings) \
├── data/ \
│ ├── raw/ # Original JSON files \
│ ├── processed/ # Cleaned + split datasets \
│ \
├── notebooks/ # EDA, preprocessing \
│ \
├── src/ \
│ ├── data_processing.py # Loading + preprocessing \
│ ├── models.py # All models (TF-IDF, LGBM, BERT, etc.) \
│ ├── evaluation.py # Metrics + plots \
│ ├── train.py \
│ ├── evaluate.py \
│ ├── inference.py \
│ └── utils.py \
│
├── models/ # Saved models \
├── results/ # Metrics, plots \
├── main.py # CLI entry point \
├── requirements.txt \
└── README.md

---

# ⚙️ Installation

## 1. Create environment


```bash
pip install -r requirements.txt
```

### 📊 Data

The dataset consists of ~5000 problems in JSON format.

Each sample includes:

problem description,
input/output specifications,
source code,
tags (multi-label)

### 🧪 Usage

1. First, run the notebooks to explore and prepare the data 
    EDA : `notebooks/01_EDA.ipynb`
    Preprocessing : `notebooks/02_preprocessing.ipynb`
2. Train a model (already done, you can skip it).

**Important:** Choose the config file corresponding to the model you want to use

```bash
python main.py --config configs/tfidf_lr.yaml --train
```

3. Evaluate a model (already done, you can check outputs in the diectory `results/`)

```bash
python main.py --config configs/tfidf_lr.yaml --evaluate
```
Outputs:

```
classification report
per-label metrics plots
macro / micro F1 scores
```

4. Predict a single sample

Choose (or put your own!) a sample from the data/samples directory and append it to the CLI command

```bash
python main.py \
  --config configs/tfidf_lr.yaml \
  --predict data/samples/sample_297.json
```
Example output:

```markdown
===== PREDICTION =====
Predicted: ['math', 'greedy']
True     : ['math']
🟡 PARTIAL MATCH
```

### 🧠 Configuration System

Each model is controlled via YAML config files.

Example:

```yaml
model:
  name: tfidf_lgbm

tfidf:
  max_features: 10000
  ngram_range: [1, 2]

chain:
  n_chains: 20
  threshold: 0.5

data:
  column_to_use: cleaned_input
```

### 🔬 Models Implemented

| Model           | Type          | Notes                       |
| --------------- | ------------- | --------------------------- |
| Random          | Baseline      | sanity check                |
| TF-IDF + LR     | Linear        | weak baseline               |
| LGBM Chains     | Ensemble      | captures label dependencies |
| TF-IDF + SVM    | Linear        | good baseline               |
| BERT + CodeBERT | Multimodal    | good performance            |

<!-- ## 📈 Résultats

| Modèle | Métrique 1 | Métrique 2 | Temps entraînement |
|--------|-----------|-----------|-------------------|
| Baseline | 0.75 | 0.68 | 2 min |
| XGBoost | 0.88 | 0.82 | 15 min |
| **Final** | **0.90** | **0.85** | 20 min |
 -->
<!-- 
## 👤 Auteur
Aymane Aghil -->
