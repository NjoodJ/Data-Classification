<p align="center"><img src="assets/banner.png" width="100%"></p>

# Data Annotation & Classification with Tortus

Labeling movie reviews by hand inside a Jupyter notebook with **Tortus**, then training a sentiment classifier on the labels you created.

![tortus](https://github.com/NjoodJ/DataAnnotations/assets/93571826/7016a18a-cc2a-4a81-a9c6-9963f1e29767)

---

## Overview

Most real projects start without labels. This project covers that first step:

1. **Annotate** — Tortus shows reviews one at a time in a notebook widget; you click a label for each.
2. **Export** — the annotations are saved as `data/labeled_data.csv` (`review`, `label`).
3. **Train** — a classifier learns from the hand-labeled set.

Tortus is an annotation tool, not a modeling library: it produces the labels, and the models are built with Keras and scikit-learn.

---

## Pipeline

```mermaid
flowchart LR
    A[IMDB reviews] --> B[Tortus widget<br/>label 200 reviews]
    B --> C[(labeled_data.csv)]
    C --> D[fix label typos<br/>positve → positive]
    D --> L[LSTM<br/>overfits on 160 rows]
    D --> R[TF-IDF + LogReg<br/>5-fold CV]
    D --> M[majority class floor]
    style B fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
Data-Classification/
│
├── Data Classification with Tortus.ipynb
├── train_classifier.py
├── requirements.txt
├── README.md
│
└── data/
    ├── IMDB Dataset.csv      (download, not stored in the repo)
    └── labeled_data.csv      (created by the notebook)
```

---

## Data

- **Source:** IMDB Dataset of 50K Movie Reviews (Kaggle), column `review`.
- **Annotated:** 200 reviews labeled by hand as `positive` or `negative`.

---

## Results

### LSTM in the notebook (200 labeled reviews)

| Epoch | Train accuracy | Validation accuracy |
|-------|----------------|---------------------|
| 3 | 0.650 | 0.650 |
| 4 | 0.863 | 0.550 |
| 5 | 0.969 | 0.625 |

With 160 training reviews and a 256-dimension embedding, the LSTM memorizes the training set (97% train accuracy) while validation accuracy stays near chance. **200 labels are too few for a neural network trained from scratch.**

### What to use with few labels

`train_classifier.py` compares, with 5-fold cross-validation on the same labels:

| Model | Why |
|-------|-----|
| Majority class | The floor any model must beat |
| TF-IDF + Logistic Regression | Few parameters per feature, strong regularization, works with hundreds of examples |

It also fixes a label typo from the annotation session (`positve` → `positive`).

```bash
python train_classifier.py --labels data/labeled_data.csv
```

---

## Lessons

| Observation | Takeaway |
|-------------|----------|
| Train accuracy 97%, validation 62% | Overfitting: the model is too large for the data |
| A typo in a label name created a third class | Fix the label set in the annotation tool before labeling starts |
| 200 labels in one session | Use a simple model first, or a pretrained model with few-shot fine-tuning, before training deep networks from scratch |

---

## Installation & Running

```bash
conda create -n tortus-annotation python=3.11 -y
conda activate tortus-annotation

pip install -r requirements.txt

jupyter notebook "Data Classification with Tortus.ipynb"
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Annotation | Tortus (Jupyter widget) |
| Deep model | TensorFlow / Keras LSTM |
| Baseline | scikit-learn TF-IDF + Logistic Regression |
| Data | pandas |
