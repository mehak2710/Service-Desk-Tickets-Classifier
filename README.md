# 🎫 Service Desk Ticket Classifier

A compact **PyTorch** neural network, wrapped in a **Streamlit** UI, that automatically routes incoming support tickets to the correct team — Technical, Billing, Account, Shipping, or General.

**🔗 Live demo:** [https://service-desk-tickets-classifier-qxzv79atbh35jzbwkudrpo.streamlit.app/]

## Overview

Every support ticket has to land with the right team before anyone can act on it. This project trains a lightweight feed-forward network on TF-IDF vectors of ticket text and classifies new tickets in real time, with an interactive dashboard for tuning and evaluating the model.

## Features

- **Text preprocessing** — lowercasing, punctuation/digit stripping, whitespace normalization
- **Vectorization** — TF-IDF (unigrams + bigrams, 1,500 features)
- **Stratified train/validation split** to preserve category ratios
- **Compact PyTorch model** — `Linear → ReLU → Dropout → Linear`
- **Tunable hyperparameters** via the sidebar — batch size, learning rate, weight decay, dropout, epochs
- **Class imbalance handling** — optional class-weighted `CrossEntropyLoss`
- **Evaluation** — accuracy, weighted F1, and a confusion matrix to spot overlapping categories
- **Live inference** — classify any new ticket text and see per-category confidence
- **Custom themed UI** — gradient header, dark sidebar, card-based layout via `style.css`

## Tech stack

| Layer | Tool |
|---|---|
| Model | PyTorch |
| Vectorization | scikit-learn (`TfidfVectorizer`) |
| Metrics | scikit-learn (`accuracy_score`, `f1_score`, `confusion_matrix`) |
| UI | Streamlit |
| Charts | Matplotlib + Seaborn |

## Project structure

```
ticket-classifier/
├── app.py             # Streamlit app: data, model, training, evaluation, UI
├── style.css           # Custom theme (gradient header, dark sidebar, cards)
├── requirements.txt     # Python dependencies
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/ticket-classifier.git
cd ticket-classifier
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

1. Adjust hyperparameters in the sidebar (batch size, learning rate, weight decay, dropout, epochs).
2. Click **Train model**.
3. Review the training loss curve, accuracy, weighted F1, and confusion matrix.
4. Paste a new ticket description into the text box and click **Classify ticket** to see the predicted category.

## Model details

```
Input (TF-IDF vector, 1500-dim)
        │
   Linear(1500 → 64)
        │
       ReLU
        │
     Dropout
        │
   Linear(64 → num_classes)
```

Trained with the Adam optimizer and cross-entropy loss (optionally class-weighted via `sklearn.utils.class_weight.compute_class_weight`) to counter the imbalance between high-volume categories like *Technical* and low-volume ones like *General*.

## Evaluation

- **Accuracy** — overall proportion of correctly routed tickets
- **Weighted F1** — accounts for class imbalance across categories
- **Confusion matrix** — highlights which categories get mislabeled or overlap (e.g. *Billing* vs. *Account* tickets often share vocabulary)
