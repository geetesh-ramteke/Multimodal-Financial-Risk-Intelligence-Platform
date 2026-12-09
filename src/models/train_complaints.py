"""Financial complaint classification.

--model tfidf: tune a TF-IDF + Logistic Regression baseline on validation macro-F1.
--model bert: fine-tune a BERT-family model and select its checkpoint on validation macro-F1.
"""
import argparse
import joblib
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
    tr, tmp = train_test_split(
        df, test_size=0.3, stratify=df["category"], random_state=SEED
    )
    va, te = train_test_split(
        tmp, test_size=0.5, stratify=tmp["category"], random_state=SEED
    )
    return tr, va, te


def train_tfidf(tr, va, te):
    """Select C using validation macro-F1; score the held-out test set once."""
    candidates = []
    for c_value in (0.5, 1.0, 2.0, 5.0, 10.0):
        pipe = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, sublinear_tf=True
            ),
            LogisticRegression(
                max_iter=2000, C=c_value, class_weight="balanced"
            ),
        )
        pipe.fit(tr["text"], tr["category"])
        val_pred = pipe.predict(va["text"])
        val_macro_f1 = float(
            f1_score(va["category"], val_pred, average="macro")
        )
        candidates.append((val_macro_f1, c_value, pipe))
        print(f"TF-IDF C={c_value:g} validation macro-F1={val_macro_f1:.4f}")

    best_score, best_c, best_pipe = max(candidates, key=lambda item: item[0])
    test_pred = best_pipe.predict(te["text"])
    joblib.dump(best_pipe, ARTIFACT_DIR / "complaint_tfidf.joblib")
    return test_pred, {"validation_macro_f1": best_score, "selected_C": best_c}


def train_bert(tr, va, te, epochs=2, bs=32, lr=3e-5, max_len=128):
    """Fine-tune DistilBERT and select the checkpoint using validation macro-F1."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    labels = sorted(tr["category"].unique())
    label_to_id = {label: idx for idx, label in enumerate(labels)}
    if set(va["category"].unique()) - set(labels) or set(te["category"].unique()) - set(labels):
        raise ValueError("Validation/test contain labels absent from the training split")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id=label_to_id,
    ).to(device)

    def encode(frame):
        encoded = tokenizer(
            list(frame["text"]), truncation=True, padding="max_length",
            max_length=max_len, return_tensors="pt",
        )
        target = torch.tensor(
            frame["category"].map(label_to_id).values, dtype=torch.long
        )
        return TensorDataset(
            encoded["input_ids"], encoded["attention_mask"], target
        )

    train_loader = DataLoader(encode(tr), batch_size=bs, shuffle=True)
    val_loader = DataLoader(encode(va), batch_size=bs, shuffle=False)
    test_loader = DataLoader(encode(te), batch_size=bs, shuffle=False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=max(1, epochs * len(train_loader)),
        pct_start=0.1,
    )

    best_macro_f1, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        for step, (ids, mask, target) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                labels=target.to(device),
            )
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step % 50 == 0:
                print(
                    f"epoch {epoch + 1} step {step}/{len(train_loader)} "
                    f"loss={output.loss.item():.4f}"
                )

        model.eval()
        val_predictions, val_targets = [], []
        with torch.no_grad():
            for ids, mask, target in val_loader:
                logits = model(
                    input_ids=ids.to(device), attention_mask=mask.to(device)
                ).logits
                val_predictions.extend(logits.argmax(-1).cpu().numpy())
                val_targets.extend(target.numpy())

        score = f1_score(val_targets, val_predictions, average="macro")
        print(f"epoch {epoch + 1}: validation_macro_f1={score:.4f}")
        if score > best_macro_f1:
            best_macro_f1 = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("BERT training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(device).eval()

    test_predictions = []
    with torch.no_grad():
        for ids, mask, _ in test_loader:
            logits = model(
                input_ids=ids.to(device), attention_mask=mask.to(device)
            ).logits
            test_predictions.extend(logits.argmax(-1).cpu().numpy())

    output_dir = ARTIFACT_DIR / "complaint_bert"
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return np.asarray(labels)[np.asarray(test_predictions)], {
        "validation_macro_f1": float(best_macro_f1)
    }


def run(args):
    df = pd.read_csv(DATA_DIR / "complaints.csv")
    tr, va, te = split(df)

    if args.model == "bert":
        predictions, selection_metrics = train_bert(
            tr, va, te, epochs=args.epochs
        )
    else:
        predictions, selection_metrics = train_tfidf(tr, va, te)

    # Test labels are used only for this final report.
    report = classification_report(
        te["category"], predictions, output_dict=True, zero_division=0
    )
    print(classification_report(te["category"], predictions, zero_division=0))
    update_metrics(
        f"complaints_{args.model}",
        {
            **selection_metrics,
            "macro_f1": float(
                f1_score(te["category"], predictions, average="macro")
            ),
            "accuracy": float(report["accuracy"]),
            "per_class": {
                key: value for key, value in report.items()
                if isinstance(value, dict)
            },
        },
    )
    (ARTIFACT_DIR / "complaint_backend.txt").write_text(args.model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tfidf", "bert"], default="tfidf")
    parser.add_argument("--epochs", type=int, default=2)
    run(parser.parse_args())
