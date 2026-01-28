# -*- coding: utf-8 -*-
import os
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)


# =============================
# CONFIG
# =============================
DATA_DIR = Path("data")
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV  = DATA_DIR / "test.csv"
SAMPLE_SUB_CSV = DATA_DIR / "sample_submission.csv"

id_col = "PetID"
text_col = "Description"
target_col = "AdoptionSpeed"  # 1..4

LABEL_MIN = 1
LABEL_MAX = 4
N_CLASSES = LABEL_MAX - LABEL_MIN + 1  # 4

MODEL_NAME = "distilbert-base-uncased"

N_SPLITS = 5
SEED = 42

MAX_LEN = 128

EPOCHS = 3
TRAIN_BS = 8                 # для GTX 1050 4GB обычно ок
EVAL_BS = 32
GRAD_ACCUM = 4               # эффективный batch = TRAIN_BS * GRAD_ACCUM
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

USE_FP16 = True              # fp16 ускоряет на CUDA

NUM_WORKERS = 0              # Windows-safe
PIN_MEMORY = True

OUT_DIR = Path("distilbert_runs")
OUT_DIR.mkdir(exist_ok=True)


# =============================
# Utils
# =============================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def qwk(y_true_1_4, y_pred_1_4):
    return cohen_kappa_score(y_true_1_4, y_pred_1_4, weights="quadratic")

def to_zero_based(y_1_4: np.ndarray) -> np.ndarray:
    return (y_1_4 - LABEL_MIN).astype(int)

def to_one_based(y_0_3: np.ndarray) -> np.ndarray:
    return (y_0_3 + LABEL_MIN).astype(int)

def expected_score_from_proba(proba_0_3: np.ndarray) -> np.ndarray:
    # proba for classes 0..3 -> expected class in 1..4
    w = np.array([1, 2, 3, 4], dtype=np.float32)
    return (proba_0_3 * w[None, :]).sum(axis=1)

def apply_thresholds(scores_1_4: np.ndarray, thr: tuple[float, float, float]) -> np.ndarray:
    t1, t2, t3 = thr
    pred = np.ones(len(scores_1_4), dtype=int)
    pred[scores_1_4 >= t1] = 2
    pred[scores_1_4 >= t2] = 3
    pred[scores_1_4 >= t3] = 4
    return pred

def optimize_thresholds_qwk(scores_1_4: np.ndarray, y_true_1_4: np.ndarray,
                            n_iter: int = 30, step: float = 0.02) -> tuple[tuple[float, float, float], float]:
    # старт — по квартилям
    t1, t2, t3 = np.quantile(scores_1_4, [0.25, 0.50, 0.75]).tolist()
    t1, t2, t3 = float(t1), float(max(t2, t1 + 1e-4)), float(max(t3, t2 + 1e-4))

    best_thr = (t1, t2, t3)
    best_q = qwk(y_true_1_4, apply_thresholds(scores_1_4, best_thr))

    lo, hi = float(scores_1_4.min()), float(scores_1_4.max())

    for _ in range(n_iter):
        improved = False
        for k in range(3):
            base = best_thr[k]
            grid = np.arange(base - 10*step, base + 10*step + 1e-9, step, dtype=np.float32)
            grid = np.clip(grid, lo, hi)

            local_best_thr = best_thr
            local_best_q = best_q

            for v in grid:
                cur = list(best_thr)
                cur[k] = float(v)
                if not (cur[0] < cur[1] < cur[2]):
                    continue
                q = qwk(y_true_1_4, apply_thresholds(scores_1_4, tuple(cur)))
                if q > local_best_q:
                    local_best_q = q
                    local_best_thr = tuple(cur)
                    improved = True

            best_thr, best_q = local_best_thr, local_best_q

        if not improved:
            step *= 0.5
            if step < 1e-4:
                break

    return best_thr, best_q


# =============================
# Dataset
# =============================
class TextDS(Dataset):
    def __init__(self, texts, tokenizer, max_len=128, labels=None):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        txt = self.texts[idx]
        enc = self.tokenizer(
            txt,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# =============================
# Train / Eval loops
# =============================
def train_one_epoch(model, loader, optimizer, scheduler, device, scaler=None):
    model.train()
    total_loss = 0.0
    n = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, 1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss / GRAD_ACCUM

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if step % GRAD_ACCUM == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        bs = input_ids.size(0)
        total_loss += loss.item() * bs * GRAD_ACCUM
        n += bs

    return total_loss / max(n, 1)


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attn_mask = batch["attention_mask"].to(device, non_blocking=True)

        out = model(input_ids=input_ids, attention_mask=attn_mask)
        logits = out.logits
        p = F.softmax(logits, dim=1).float().cpu().numpy()
        probs.append(p)

    return np.vstack(probs)


def build_optimizer(model):
    # AdamW по best practice: weight decay не применяем к bias/LayerNorm
    no_decay = ["bias", "LayerNorm.weight"]
    params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if any(nd in n for nd in no_decay) else WEIGHT_DECAY
        params.append({"params": [p], "weight_decay": wd})

    return torch.optim.AdamW(params, lr=LR)


# =============================
# MAIN
# =============================
def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    # sanity
    print("Train shape:", train_df.shape)
    print("Test shape :", test_df.shape)
    print("Target dist:\n", train_df[target_col].value_counts().sort_index())

    texts_train = train_df[text_col].fillna("").astype(str).values
    texts_test  = test_df[text_col].fillna("").astype(str).values

    y_1_4 = train_df[target_col].astype(int).values
    y = to_zero_based(y_1_4)  # 0..3
    groups = train_df[id_col].astype(str).values

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    gkf = GroupKFold(n_splits=N_SPLITS)

    oof_proba = np.zeros((len(train_df), N_CLASSES), dtype=np.float32)
    test_proba_folds = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(texts_train, y, groups=groups), 1):
        print(f"\n========== FOLD {fold}/{N_SPLITS} ==========")

        tr_texts = texts_train[tr_idx]
        va_texts = texts_train[va_idx]
        y_tr = y[tr_idx]
        y_va = y[va_idx]

        ds_tr = TextDS(tr_texts, tokenizer, max_len=MAX_LEN, labels=y_tr)
        ds_va = TextDS(va_texts, tokenizer, max_len=MAX_LEN, labels=None)  # labels не нужны для predict
        ds_te = TextDS(texts_test, tokenizer, max_len=MAX_LEN, labels=None)

        dl_tr = DataLoader(ds_tr, batch_size=TRAIN_BS, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        dl_va = DataLoader(ds_va, batch_size=EVAL_BS, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        dl_te = DataLoader(ds_te, batch_size=EVAL_BS, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=N_CLASSES
        ).to(device)

        optimizer = build_optimizer(model)

        steps_per_epoch = math.ceil(len(dl_tr) / 1)  # loader steps
        # учитываем grad accumulation (optimizer.step делаем раз в GRAD_ACCUM)
        total_update_steps = math.ceil(steps_per_epoch / GRAD_ACCUM) * EPOCHS
        warmup_steps = int(total_update_steps * WARMUP_RATIO)

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_update_steps
        )

        scaler = torch.cuda.amp.GradScaler(enabled=(USE_FP16 and device.type == "cuda"))

        best_qwk = -1.0
        best_path = OUT_DIR / f"best_fold_{fold}.pt"

        for epoch in range(1, EPOCHS + 1):
            tr_loss = train_one_epoch(model, dl_tr, optimizer, scheduler, device, scaler=scaler)
            va_proba = predict_proba(model, dl_va, device)

            # argmax (1..4)
            va_pred_0_3 = va_proba.argmax(axis=1).astype(int)
            va_pred_1_4 = to_one_based(va_pred_0_3)
            y_va_1_4 = to_one_based(y_va)

            q = qwk(y_va_1_4, va_pred_1_4)

            print(f"Epoch {epoch}/{EPOCHS} | train_loss={tr_loss:.4f} | val_QWK(argmax)={q:.4f}")

            if q > best_qwk:
                best_qwk = q
                torch.save(model.state_dict(), best_path)

        # load best
        model.load_state_dict(torch.load(best_path, map_location=device))

        # OOF proba for val
        va_proba = predict_proba(model, dl_va, device)
        oof_proba[va_idx] = va_proba

        # test proba for this fold
        te_proba = predict_proba(model, dl_te, device)
        test_proba_folds.append(te_proba)

        print(f"Best fold {fold} QWK(argmax): {best_qwk:.4f}")

    # =============================
    # OOF evaluation + threshold optimization
    # =============================
    oof_pred_0_3 = oof_proba.argmax(axis=1).astype(int)
    oof_pred_1_4 = to_one_based(oof_pred_0_3)

    print("\n========== OOF RESULTS ==========")
    print("OOF QWK (argmax):", round(qwk(y_1_4, oof_pred_1_4), 5))

    oof_scores = expected_score_from_proba(oof_proba)
    best_thr, best_thr_q = optimize_thresholds_qwk(oof_scores, y_1_4, n_iter=30, step=0.02)
    oof_pred_thr = apply_thresholds(oof_scores, best_thr)

    print("Best thresholds:", best_thr)
    print("OOF QWK (thresholded):", round(best_thr_q, 5))

    # =============================
    # Test prediction (avg folds) + thresholds + submission
    # =============================
    test_proba = np.mean(np.stack(test_proba_folds, axis=0), axis=0).astype(np.float32)
    test_scores = expected_score_from_proba(test_proba)
    test_pred_1_4 = apply_thresholds(test_scores, best_thr).astype(int)

    submission = pd.DataFrame({
        id_col: test_df[id_col].astype(str),
        target_col: test_pred_1_4
    })
    submission.to_csv("submission.csv", index=False)
    print("\nSaved submission.csv")

    if SAMPLE_SUB_CSV.exists():
        sample = pd.read_csv(SAMPLE_SUB_CSV)
        print("Sample columns:", sample.columns.tolist())
        print("Your columns  :", submission.columns.tolist())


if __name__ == "__main__":
    main()
