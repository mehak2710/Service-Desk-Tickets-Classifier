"""
Service Desk Ticket Classifier
A simple PyTorch + Streamlit app that routes support tickets to the right category.
"""

import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

torch.manual_seed(42)
np.random.seed(42)

st.set_page_config(page_title="Ticket Classifier", layout="centered")

with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="app-header">
        <h1>🎫 Service Desk Ticket Classifier</h1>
        <p>A compact PyTorch neural net that learns to route tickets to the correct team.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- 1. Sample data (intentionally imbalanced) ----------
DATA = {
    "Technical": [
        "App keeps crashing on startup", "Cannot login, password reset not working",
        "Error 500 when loading dashboard", "System freezes after update",
        "Unable to connect to VPN", "Software crashes when exporting report",
        "Login page shows blank screen", "Application is extremely slow today",
        "Getting a bug when uploading files", "Server is down, cannot access portal",
        "The app crashed and lost my work", "Two factor authentication not sending code",
        "Website throws 404 error on checkout", "Integration with API is failing",
        "Mobile app force closes on open",
    ] * 3,
    "Billing": [
        "I was charged twice this month", "Invoice amount looks incorrect",
        "Need a refund for cancelled subscription", "Where can I download my invoice",
        "My card was declined but money was deducted", "Billing cycle date is wrong",
        "Please update my payment method", "Charged after I cancelled plan",
        "Tax amount on invoice seems wrong", "Requesting a copy of last receipt",
    ] * 2,
    "Account": [
        "How do I change my email address", "Need to update my profile details",
        "Want to delete my account permanently", "Cannot change my username",
        "Please merge my two accounts", "How to reset my security questions",
        "Account got suspended, please help", "Unable to verify my email",
    ] * 2,
    "Shipping": [
        "My order has not arrived yet", "Package shows delivered but I did not get it",
        "Wrong item was shipped to me", "Need to change delivery address",
        "Tracking number is not updating", "Order arrived damaged",
    ] * 2,
    "General": [
        "What are your support hours", "Do you offer discounts for students",
        "How can I contact the sales team", "Is there a mobile app available",
    ],
}
rows = [(text, cat) for cat, texts in DATA.items() for text in texts]
df = pd.DataFrame(rows, columns=["text", "category"])


def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


df["clean_text"] = df["text"].apply(clean_text)

with st.expander("📊 Preview training data"):
    st.write(f"Total tickets: {len(df)}")
    st.bar_chart(df["category"].value_counts())
    st.dataframe(df.sample(8, random_state=1)[["text", "category"]])

st.sidebar.markdown("## ⚙️ Training settings")

# ---------- 2. Hyperparameters ----------
batch_size = st.sidebar.select_slider("Batch size", options=[8, 16, 32, 64], value=16)
lr = st.sidebar.select_slider("Learning rate", options=[0.0005, 0.001, 0.005, 0.01], value=0.001)
weight_decay = st.sidebar.select_slider("Weight decay (L2 reg)", options=[0.0, 1e-5, 1e-4, 1e-3], value=1e-4)
dropout = st.sidebar.slider("Dropout", 0.0, 0.6, 0.3, 0.1)
epochs = st.sidebar.slider("Epochs", 5, 100, 30, 5)
use_class_weights = st.sidebar.checkbox("Use class-weighted loss (handle imbalance)", value=True)


# ---------- 3. Model ----------
class TicketClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


if st.button("🚀 Train model", type="primary"):
    # Vectorize text -> TF-IDF vectors
    vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["clean_text"]).toarray()

    le = LabelEncoder()
    y = le.fit_transform(df["category"])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    model = TicketClassifier(X_train.shape[1], 64, len(le.classes_), dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    if use_class_weights:
        class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    losses = []
    progress = st.progress(0, text="Training...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        losses.append(epoch_loss / len(train_loader.dataset))
        progress.progress((epoch + 1) / epochs, text=f"Epoch {epoch+1}/{epochs} - loss {losses[-1]:.3f}")

    model.eval()
    with torch.no_grad():
        val_preds = model(X_val_t).argmax(dim=1).numpy()

    acc = accuracy_score(y_val, val_preds)
    f1 = f1_score(y_val, val_preds, average="weighted")

    # Save everything needed for live predictions
    st.session_state.update(
        model=model, vectorizer=vectorizer, label_encoder=le,
        trained=True, losses=losses, acc=acc, f1=f1,
        y_val=y_val, val_preds=val_preds,
    )

# ---------- 4. Results ----------
if st.session_state.get("trained"):
    col1, col2 = st.columns(2)
    col1.markdown(
        f"""<div class="metric-card accent">
                <div class="label">Validation accuracy</div>
                <div class="value">{st.session_state['acc']:.1%}</div>
            </div>""",
        unsafe_allow_html=True,
    )
    col2.markdown(
        f"""<div class="metric-card success">
                <div class="label">Weighted F1 score</div>
                <div class="value">{st.session_state['f1']:.1%}</div>
            </div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-card"><h3>📉 Training loss</h3>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(st.session_state["losses"], color="#4f46e5", linewidth=2)
    ax.fill_between(range(len(st.session_state["losses"])), st.session_state["losses"], alpha=0.08, color="#4f46e5")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card"><h3>🧩 Confusion matrix</h3>', unsafe_allow_html=True)
    le = st.session_state["label_encoder"]
    cm = confusion_matrix(st.session_state["y_val"], st.session_state["val_preds"])
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=le.classes_, yticklabels=le.classes_, ax=ax2, cbar=False, linewidths=1, linecolor="white")
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    st.pyplot(fig2)
    st.caption("Off-diagonal cells show which categories get confused with each other.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card"><h3>🔮 Try it: classify a new ticket</h3>', unsafe_allow_html=True)
    user_text = st.text_area("Paste a ticket description", "The app crashes every time I try to log in", label_visibility="collapsed")
    if st.button("Classify ticket"):
        model = st.session_state["model"]
        vectorizer = st.session_state["vectorizer"]
        vec = vectorizer.transform([clean_text(user_text)]).toarray()
        with torch.no_grad():
            logits = model(torch.tensor(vec, dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).numpy()[0]
        pred_idx = probs.argmax()
        st.markdown(
            f'Predicted category: <span class="badge">{le.classes_[pred_idx]}</span>',
            unsafe_allow_html=True,
        )
        prob_df = pd.DataFrame({"category": le.classes_, "confidence": probs}).sort_values(
            "confidence", ascending=False
        )
        st.bar_chart(prob_df.set_index("category"))
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Adjust settings in the sidebar and click **Train model** to get started.")
   