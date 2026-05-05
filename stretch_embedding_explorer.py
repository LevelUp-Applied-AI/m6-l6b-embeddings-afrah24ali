import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import torch
from transformers import DistilBertTokenizer, DistilBertModel


# =========================
# 1. LOAD GLOVE
# =========================
def load_glove(filepath):
    embeddings = {}

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            word = parts[0]
            try:
                vector = np.array(parts[1:], dtype=np.float32)
                embeddings[word] = vector
            except:
                continue

    return embeddings


# =========================
# 2. SAMPLE WORDS (200 words)
# =========================
def sample_words(glove, n_per_cat=40):
    categories = {
        "countries": [],
        "sports": [],
        "technology": [],
        "emotions": [],
        "business": []
    }

    country_keys = ["jordan","france","germany","canada","brazil","usa","china","italy","spain"]
    sports_keys = ["football","basketball","tennis","cricket","swimming","soccer","team"]
    tech_keys = ["computer","internet","software","ai","robot","data","system"]
    emotion_keys = ["happy","sad","angry","fear","joy","love","hate"]
    business_keys = ["market","money","bank","profit","economy","trade","stock"]

    for w in glove.keys():
        if any(k in w for k in country_keys):
            categories["countries"].append(w)
        elif any(k in w for k in sports_keys):
            categories["sports"].append(w)
        elif any(k in w for k in tech_keys):
            categories["technology"].append(w)
        elif any(k in w for k in emotion_keys):
            categories["emotions"].append(w)
        elif any(k in w for k in business_keys):
            categories["business"].append(w)

    words, labels = [], []

    for cat, ws in categories.items():
        ws = ws[:n_per_cat]
        for w in ws:
            words.append(w)
            labels.append(cat)

    return words, labels


# =========================
# 3. REDUCTION
# =========================
def reduce_2d(X, method="tsne"):
    X = np.array(X)

    if method == "pca":
        return PCA(n_components=2).fit_transform(X)

    X_50 = PCA(n_components=min(50, X.shape[0]-1)).fit_transform(X)

    return TSNE(
        n_components=2,
        perplexity=min(30, X.shape[0]-1),
        random_state=42
    ).fit_transform(X_50)


# =========================
# 4. PLOT
# =========================
def plot_2d(X, labels, title, annotate_words=None):
    plt.figure(figsize=(10, 7))

    unique_labels = list(set(labels))
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for i, ul in enumerate(unique_labels):
        idx = [j for j, l in enumerate(labels) if l == ul]
        plt.scatter(X[idx, 0], X[idx, 1], label=ul, color=colors[i])

    if annotate_words:
        for i, word in enumerate(annotate_words):
            plt.annotate(word, (X[i, 0], X[i, 1]), fontsize=8)

    plt.title(title)
    plt.legend()
    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/{title.replace(' ', '_')}.png")

    plt.show()


# =========================
# 5. WORD PIPELINE
# =========================
def word_pipeline(glove):
    words, labels = sample_words(glove)

    X, valid_words, valid_labels = [], [], []

    for w, l in zip(words, labels):
        if w in glove:
            X.append(glove[w])
            valid_words.append(w)
            valid_labels.append(l)

    X = np.array(X)

    X_pca = reduce_2d(X, "pca")
    X_tsne = reduce_2d(X, "tsne")

    plot_2d(X_pca, valid_labels, "GloVe PCA", valid_words[:10])
    plot_2d(X_tsne, valid_labels, "GloVe t-SNE", valid_words[:10])


# =========================
# 6. DISTILBERT
# =========================
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model = DistilBertModel.from_pretrained("distilbert-base-uncased")


def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    token_embeddings = outputs.last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()

    summed = torch.sum(token_embeddings * mask, 1)
    counts = torch.clamp(mask.sum(1), min=1e-9)

    return (summed / counts).squeeze().numpy()


# =========================
# 7. DOCUMENT PIPELINE
# =========================
def doc_pipeline(csv_path):
    df = pd.read_csv(csv_path)

    df.columns = df.columns.str.strip().str.lower()

    print("Columns:", df.columns.tolist())

    df = df.sample(min(20, len(df)), random_state=42)

    texts = df["text"].tolist()
    labels = df["category"].tolist()

    embeddings = np.array([get_embedding(t) for t in texts])

    X_pca = reduce_2d(embeddings, "pca")
    X_tsne = reduce_2d(embeddings, "tsne")

    plot_2d(X_pca, labels, "BBC PCA")
    plot_2d(X_tsne, labels, "BBC t-SNE")


# =========================
# 8. MAIN
# =========================
if __name__ == "__main__":
    glove_path = "data/glove_50k_50d.txt"
    csv_path = "data/bbc_news.csv"

    print("Loading GloVe...")
    glove = load_glove(glove_path)

    print("Word embeddings...")
    word_pipeline(glove)

    print("Document embeddings...")
    doc_pipeline(csv_path)

    print("Done.")