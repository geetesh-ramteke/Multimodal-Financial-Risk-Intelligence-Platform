"""Financial complaint classification.

 --model tfidf  : TF-IDF + Logistic Regression baseline (fast, CPU, default)
 --model bert   : fine-tune a BERT-family model with PyTorch / Hugging Face (needs requirements-nlp.txt)
"""
import argparse
import joblib
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from src.config import ARTIFACT_DIR, BERT_MODEL, DATA_DIR, SEED
from src.models.common import update_metrics


def split(df):
    tr, tmp = train_test_split(df, test_size=0.3, stratify=df["category"], random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.5, stratify=tmp["category"], random_state=SEED)
    return tr, va, te


def train_tfidf(tr, te):
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))
    pipe.fit(tr["text"], tr["category"])
    pred = pipe.predict(te["text"])
    joblib.dump(pipe, ARTIFACT_DIR / "complaint_tfidf.joblib")
    return pred


def train_bert(tr, va, te, epochs=2, bs=32, lr=3e-5, max_len=128):
    """Fine-tune DistilBERT and select the checkpoint using validation macro-F1."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    labels = sorted(tr["category"].unique())
    l2i = {label: idx for idx, label in enumerate(labels)}
    if set(va["category"].unique()) - set(labels) or set(te["category"].unique()) - set(labels):
        raise ValueError("Validation/test contain labels absent from the training split")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i
    ).to(dev)

    def enc(frame):
        encoded = tok(list(frame["text"]), truncation=True, padding="max_length",
                      max_length=max_len, return_tensors="pt")
        target = torch.tensor(frame["category"].map(l2i).values, dtype=torch.long)
        return TensorDataset(encoded["input_ids"], encoded["attention_mask"], target)

    train_loader = DataLoader(enc(tr), batch_size=bs, shuffle=True)
    val_loader = DataLoader(enc(va), batch_size=bs, shuffle=False)
    test_loader = DataLoader(enc(te), batch_size=bs, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=max(1, epochs * len(train_loader)), pct_start=0.1
    )

    best_macro_f1, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        for step, (ids, mask, target) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=target.to(dev))
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(train_loader)} loss={output.loss.item():.4f}")

        model.eval()
        val_predictions, val_targets = [], []
        with torch.no_grad():
            for ids, mask, target in val_loader:
                logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
                val_predictions.extend(logits.argmax(-1).cpu().numpy())
                val_targets.extend(target.numpy())
        score = f1_score(val_targets, val_predictions, average="macro")
        print(f"epoch {epoch + 1}: validation_macro_f1={score:.4f}")
        if score > best_macro_f1:
            best_macro_f1 = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(dev).eval()
    predictions = []
    with torch.no_grad():
        for ids, mask, _ in test_loader:
            logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
            predictions.extend(logits.argmax(-1).cpu().numpy())

    output_dir = ARTIFACT_DIR / "complaint_bert"
    model.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)
    return np.asarray(labels)[np.asarray(predictions)]


def run(args):
    df = pd.read_csv(DATA_DIR / "complaints.csv")
    tr, va, te = split(df)
    pred = train_bert(tr, va, te, epochs=args.epochs) if args.model == "bert" else train_tfidf(tr, te)
    rep = classification_report(te["category"], pred, output_dict=True)
    print(classification_report(te["category"], pred))
    update_metrics(f"complaints_{args.model}", {"macro_f1": f1_score(te["category"], pred, average="macro"),
                                                "accuracy": rep["accuracy"], "per_class": {k: v for k, v in rep.items() if isinstance(v, dict)}})
    (ARTIFACT_DIR / "complaint_backend.txt").write_text(args.model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf", "bert"], default="tfidf")
    ap.add_argument("--epochs", type=int, default=2)
    run(ap.parse_args())
