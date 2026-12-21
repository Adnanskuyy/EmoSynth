"""Frozen training loop — spec §8 (+ calibration addendum).

Identical across every arm; the ONLY variable between arms is the training
data. Nothing here gets tuned without a spec update first.

max_len 128 · batch 32 · lr 2e-5 (AdamW, wd 0.01) · linear warmup 10% ·
5 epochs · eval each epoch on dev · checkpoint = best dev macro-F1 ·
test touched exactly once, at the end, on the best-dev checkpoint.

Calibration mode (eval_test=False) trains and selects on dev ONLY — used by
the pre-arm sweep so the test set stays sealed until the frozen config's
Arm 0 run. class_weights="balanced" exists solely for the calibration
side-arm; the arms matrix runs unweighted.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..eval.metrics import confusion, metrics_dict


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class UtteranceDataset(Dataset):
    """Tokenizes upfront; padding is dynamic per batch."""

    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.encodings = tokenizer(
            list(texts), truncation=True, max_length=max_len, padding=False
        )
        self.labels = [int(v) for v in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        item = {
            k: torch.tensor(self.encodings[k][i])
            for k in ("input_ids", "attention_mask")
        }
        item["labels"] = torch.tensor(self.labels[i])
        return item


def collate(batch):
    padded = {
        k: pad_sequence([b[k] for b in batch], batch_first=True)
        for k in ("input_ids", "attention_mask")
    }
    padded["labels"] = torch.stack([b["labels"] for b in batch])
    return padded


def load_model(model_name: str, num_labels: int):
    kwargs: dict = {"num_labels": num_labels}
    try:
        return AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
    except Exception:
        # No flash-attn on this Windows box: retry on the eager attention path.
        kwargs["attn_implementation"] = "eager"
        return AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)


def _predict(model, loader, device, amp_dtype):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"]
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                logits = model(**inputs).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            trues.extend(labels.tolist())
    return preds, trues


def _linear_warmup_decay(optimizer, warmup_steps: int, total_steps: int):
    """Version-proof linear warmup then linear decay (no transformers-private API)."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _balanced_class_weights(labels, n_classes: int) -> torch.Tensor:
    """sklearn-style balanced weights: n_samples / (n_classes * count_c)."""
    counts = np.bincount(np.asarray(labels), minlength=n_classes)
    counts = np.maximum(counts, 1)
    return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)


def train_seed(
    model_cfg: dict,
    train_cfg: dict,
    train_df,
    dev_df,
    test_df,
    seed: int,
    label_names: list[str],
    smoke: bool = False,
    eval_test: bool = True,
    save_dir: "Path | None" = None,
) -> dict:
    """Train one seed end-to-end; returns the full result record.

    eval_test=False (calibration mode): dev-only selection, test untouched.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if device == "cuda" else None
    seed_everything(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"])
    model = load_model(model_cfg["model_name"], model_cfg["num_labels"]).to(device)

    max_len = model_cfg["max_len"]
    train_ds = UtteranceDataset(train_df["utterance"], train_df["label"], tokenizer, max_len)
    dev_ds = UtteranceDataset(dev_df["utterance"], dev_df["label"], tokenizer, max_len)
    if eval_test:
        test_ds = UtteranceDataset(test_df["utterance"], test_df["label"], tokenizer, max_len)

    class_weights = None
    if train_cfg.get("class_weights") == "balanced":
        class_weights = _balanced_class_weights(
            train_df["label"], len(label_names)
        ).to(device)

    batch_size = train_cfg["batch_size"]
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    dev_loader = DataLoader(dev_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate)

    epochs = 1 if smoke else train_cfg["epochs"]
    total_steps = epochs * len(train_loader)
    warmup_steps = int(train_cfg["warmup_ratio"] * total_steps)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    scheduler = _linear_warmup_decay(optimizer, warmup_steps, total_steps)

    best = {"macro_f1": -1.0, "epoch": -1, "state": None}
    history = []
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(**inputs).logits
                loss = torch.nn.functional.cross_entropy(
                    logits,
                    labels,
                    weight=class_weights.to(logits.dtype) if class_weights is not None else None,
                )
            loss.backward()
            optimizer.step()
            scheduler.step()

        dev_pred, dev_true = _predict(model, dev_loader, device, amp_dtype)
        dev_m = metrics_dict(dev_true, dev_pred, label_names)
        history.append({"epoch": epoch, **dev_m})
        if dev_m["macro_f1"] > best["macro_f1"]:
            best = {
                "macro_f1": dev_m["macro_f1"],
                "epoch": epoch,
                "state": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}),
            }

    # Test is touched exactly once, on the best-dev checkpoint (spec §8).
    if eval_test:
        test_loader = DataLoader(
            test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate
        )
        model.load_state_dict(best["state"])
        model.to(device)
        test_pred, test_true = _predict(model, test_loader, device, amp_dtype)
        test_m = metrics_dict(test_true, test_pred, label_names)
        cm = confusion(test_true, test_pred, label_names).tolist()
        if save_dir is not None:
            # Deployment export: persist the best-dev checkpoint — the model
            # on disk corresponds to this run's reported test numbers.
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
    else:
        test_m, cm = None, None

    return {
        "seed": seed,
        "best_epoch": best["epoch"],
        "dev_macro_f1_best": best["macro_f1"],
        "dev_history": history,
        "test": test_m,
        "confusion_matrix": cm,
        "label_order": label_names,
        "n_train": len(train_ds),
        "n_dev": len(dev_ds),
        "n_test": len(test_ds) if eval_test else 0,
        "device": device,
        "amp": str(amp_dtype),
        "model": model_cfg["model_name"],
        "class_weights": train_cfg.get("class_weights", "none"),
        "lr": train_cfg["lr"],
        "epochs_run": epochs if not smoke else 1,
        "smoke": smoke,
        "eval_test": eval_test,
    }
