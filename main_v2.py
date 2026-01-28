# -*- coding: utf-8 -*-
import re
# import math
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import CLIPModel, CLIPProcessor


# =========================
# CONFIG
# =========================
SEED = 42
N_SPLITS = 5

DATA_DIR = Path("data")
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV  = DATA_DIR / "test.csv"

# Your structure:
IMG_TRAIN_DIR = DATA_DIR / "images" / "images" / "train"
IMG_TEST_DIR  = DATA_DIR / "images" / "images" / "test"

id_col = "PetID"
text_col = "Description"
target_col = "AdoptionSpeed"   # 1..4 (4 classes)

LABEL_MIN = 1
LABEL_MAX = 4
N_CLASSES = 4

K_IMAGES = 3  # per PetID

# CLIP backbone
CLIP_NAME = "openai/clip-vit-base-patch32"  # 512-dim

# Embedding extraction
IMG_BATCH = 64
TEXT_BATCH = 256
NUM_WORKERS = 0        # Windows-safe
PIN_MEMORY = True

# MLP ordinal head training
EPOCHS = 25
BATCH_SIZE = 256
LR = 2e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5

USE_FP16 = True

CACHE_DIR = Path("cache_clip_petfinder")
CACHE_DIR.mkdir(exist_ok=True)


# =========================
# Utils
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def qwk(y_true_1_4, y_pred_1_4):
    return cohen_kappa_score(y_true_1_4, y_pred_1_4, weights="quadratic")

def metrics(name, y_true_1_4, y_pred_1_4):
    print(f"\n=== {name} ===")
    print("acc    :", round(accuracy_score(y_true_1_4, y_pred_1_4), 4))
    print("macroF1:", round(f1_score(y_true_1_4, y_pred_1_4, average="macro"), 4))
    print("QWK    :", round(qwk(y_true_1_4, y_pred_1_4), 4))

def list_images(img_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    if not img_dir.exists():
        return []
    return [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]

# filenames like: 0a40d8c85-2.jpg -> PetID before '-' or '_'
ID_PATTERN = re.compile(r"^([A-Za-z0-9]+)[-_]")

def extract_petid_from_filename(fname: str):
    m = ID_PATTERN.match(fname)
    return m.group(1) if m else None

def build_petid_to_images(img_dir: Path):
    mapping = defaultdict(list)
    for p in list_images(img_dir):
        pid = extract_petid_from_filename(p.name)
        if pid is not None:
            mapping[pid].append(p)
    # deterministic order
    for pid in list(mapping.keys()):
        mapping[pid] = sorted(mapping[pid], key=lambda x: x.name)
    return mapping

def expected_score_from_ordinal_probs(p_gt: np.ndarray) -> np.ndarray:
    # p_gt: [N,3] for (y>1, y>2, y>3)
    return 1.0 + p_gt.sum(axis=1)

def apply_thresholds(scores_1_4: np.ndarray, thr: tuple[float, float, float]) -> np.ndarray:
    t1, t2, t3 = thr
    pred = np.ones(len(scores_1_4), dtype=int)
    pred[scores_1_4 >= t1] = 2
    pred[scores_1_4 >= t2] = 3
    pred[scores_1_4 >= t3] = 4
    return pred

def optimize_thresholds_qwk(scores_1_4: np.ndarray, y_true_1_4: np.ndarray,
                            n_iter: int = 30, step: float = 0.02):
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


# =========================
# CLIP embedding extraction
# =========================
class ClipTextDS(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i]

class ClipImageDS(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        return img, str(p)

def collate_pil_images(batch):
    # batch: list of (PIL.Image, str_path)
    imgs, paths = zip(*batch)
    return list(imgs), list(paths)

@torch.no_grad()
def clip_encode_texts(model, processor, texts, device):
    dl = DataLoader(
        ClipTextDS(texts),
        batch_size=TEXT_BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=PIN_MEMORY
    )
    out = []
    use_amp = (device.type == "cuda" and USE_FP16)
    model.eval()

    for batch in dl:
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        with torch.cuda.amp.autocast(enabled=use_amp):
            feats = model.get_text_features(**inputs)  # [B, D]
        feats = F.normalize(feats, dim=1).float().cpu().numpy().astype(np.float32)
        out.append(feats)

    return np.vstack(out)

@torch.no_grad()
def clip_encode_images(model, processor, paths, device):
    dl = DataLoader(
        ClipImageDS(paths),
        batch_size=IMG_BATCH,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=collate_pil_images
    )

    emb_by_path = {}
    use_amp = (device.type == "cuda" and USE_FP16)
    model.eval()

    for imgs, path_strs in dl:
        inputs = processor(images=imgs, return_tensors="pt")
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        with torch.cuda.amp.autocast(enabled=use_amp):
            feats = model.get_image_features(**inputs)  # [B, D]
        feats = F.normalize(feats, dim=1).float().cpu().numpy().astype(np.float32)

        for p, e in zip(path_strs, feats):
            emb_by_path[p] = e

    return emb_by_path

def build_clip_features(train_df, test_df):
    """
    Returns:
      X_train: [N_train, D_img*2 + 2 + D_text]
      X_test : [N_test , same]
    """
    cache_train = CACHE_DIR / f"X_train_clip_k{K_IMAGES}.npy"
    cache_test  = CACHE_DIR / f"X_test_clip_k{K_IMAGES}.npy"
    if cache_train.exists() and cache_test.exists():
        print("Loaded cached CLIP features.")
        return np.load(cache_train), np.load(cache_test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CLIP device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = CLIPModel.from_pretrained(CLIP_NAME).to(device)
    processor = CLIPProcessor.from_pretrained(CLIP_NAME)

    # map PetID -> image paths
    train_map = build_petid_to_images(IMG_TRAIN_DIR)
    test_map  = build_petid_to_images(IMG_TEST_DIR)

    def select_k(pid, mp):
        return mp.get(pid, [])[:K_IMAGES]

    train_pids = train_df[id_col].astype(str).values
    test_pids  = test_df[id_col].astype(str).values

    # select k images per pet
    train_img_paths_sel = []
    for pid in train_pids:
        train_img_paths_sel.extend(select_k(pid, train_map))

    test_img_paths_sel = []
    for pid in test_pids:
        test_img_paths_sel.extend(select_k(pid, test_map))

    # unique
    uniq_train_paths = sorted({str(p) for p in train_img_paths_sel})
    uniq_test_paths  = sorted({str(p) for p in test_img_paths_sel})

    # extract image embeddings
    print(f"Embedding train images (unique): {len(uniq_train_paths)}")
    emb_train = clip_encode_images(model, processor, [Path(p) for p in uniq_train_paths], device)
    print(f"Embedding test images (unique): {len(uniq_test_paths)}")
    emb_test  = clip_encode_images(model, processor, [Path(p) for p in uniq_test_paths], device)

    # text embeddings
    train_texts = train_df[text_col].fillna("").astype(str).tolist()
    test_texts  = test_df[text_col].fillna("").astype(str).tolist()

    print("Embedding train texts...")
    X_text_train = clip_encode_texts(model, processor, train_texts, device)
    print("Embedding test texts...")
    X_text_test  = clip_encode_texts(model, processor, test_texts, device)

    D = X_text_train.shape[1]  # CLIP dim

    def build_X_img(pids, mp, emb_by_path):
        X_img = np.zeros((len(pids), D * 2 + 2), dtype=np.float32)
        for i, pid in enumerate(pids):
            paths = select_k(pid, mp)
            if len(paths) == 0:
                continue
            embs = []
            for p in paths:
                e = emb_by_path.get(str(p))
                if e is not None:
                    embs.append(e)
            if len(embs) == 0:
                continue
            embs = np.stack(embs, axis=0)
            X_img[i, :D] = embs.mean(axis=0)
            X_img[i, D:2*D] = embs.max(axis=0)
            X_img[i, -2] = float(len(embs))
            X_img[i, -1] = 1.0
        return X_img

    print("Building aggregated image features...")
    X_img_train = build_X_img(train_pids, train_map, emb_train)
    X_img_test  = build_X_img(test_pids,  test_map,  emb_test)

    # final features
    X_train = np.hstack([X_img_train, X_text_train]).astype(np.float32)
    X_test  = np.hstack([X_img_test,  X_text_test]).astype(np.float32)

    np.save(cache_train, X_train)
    np.save(cache_test, X_test)
    print("Saved cached CLIP features.")

    return X_train, X_test


# =========================
# Ordinal model (3 logits)
# =========================
class OrdinalMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
#            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3)  # logits for y>1, y>2, y>3
        )

    def forward(self, x):
        return self.net(x)

def make_ordinal_targets(y_1_4: np.ndarray) -> np.ndarray:
    t = np.zeros((len(y_1_4), 3), dtype=np.float32)
    t[:, 0] = (y_1_4 > 1).astype(np.float32)
    t[:, 1] = (y_1_4 > 2).astype(np.float32)
    t[:, 2] = (y_1_4 > 3).astype(np.float32)
    return t

@torch.no_grad()
def predict_ordinal_probs(model, X, device, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i+bs]).to(device).float()
        logits = model(xb)
        p = torch.sigmoid(logits).float().cpu().numpy()
        out.append(p)
    return np.vstack(out)

def train_fold(X_tr, y_tr_1_4, X_va, y_va_1_4, device):
    y_tr_ord = make_ordinal_targets(y_tr_1_4)

    ds_tr = torch.utils.data.TensorDataset(
        torch.from_numpy(X_tr).float(),
        torch.from_numpy(y_tr_ord).float()
    )
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=0, pin_memory=PIN_MEMORY)

    model = OrdinalMLP(in_dim=X_tr.shape[1], hidden=512, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_FP16 and device.type == "cuda"))
    bce = nn.BCEWithLogitsLoss()

    best_q = -1.0
    best_state = None
    bad = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n = 0

        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                logits = model(xb)
                loss = bce(logits, yb)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            total_loss += float(loss.item()) * xb.size(0)
            n += xb.size(0)

        # validation (quick)
        p_va = predict_ordinal_probs(model, X_va, device)
        pred_quick = 1 + (p_va[:, 0] > 0.5).astype(int) + (p_va[:, 1] > 0.5).astype(int) + (p_va[:, 2] > 0.5).astype(int)
        q = qwk(y_va_1_4, pred_quick)

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d}/{EPOCHS} | loss={total_loss/max(n,1):.4f} | val_QWK(quick)={q:.4f}")

        if q > best_q + 1e-5:
            best_q = q
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    y_1_4 = train_df[target_col].astype(int).values
    groups = train_df[id_col].astype(str).values

    print("Train:", train_df.shape, " Test:", test_df.shape)
    print("Target dist:\n", train_df[target_col].value_counts().sort_index())

    # 1) Build CLIP joint features (image+text)
    X_train, X_test = build_clip_features(train_df, test_df)
    print("X_train:", X_train.shape, "X_test:", X_test.shape)

    # 2) CV training ordinal MLP on embeddings
    gkf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_p = np.zeros((len(train_df), 3), dtype=np.float32)
    test_p_folds = []

    for fold, (tr, va) in enumerate(gkf.split(X_train, y_1_4, groups=groups), 1):
        print(f"\n========== FOLD {fold}/{N_SPLITS} ==========")

        model = train_fold(
            X_train[tr], y_1_4[tr],
            X_train[va], y_1_4[va],
            device
        )

        p_va = predict_ordinal_probs(model, X_train[va], device)
        oof_p[va] = p_va

        p_te = predict_ordinal_probs(model, X_test, device)
        test_p_folds.append(p_te)

        pred_quick = 1 + (p_va[:, 0] > 0.5).astype(int) + (p_va[:, 1] > 0.5).astype(int) + (p_va[:, 2] > 0.5).astype(int)
        print(f"Fold {fold} QWK(quick)={qwk(y_1_4[va], pred_quick):.4f}")

    # 3) OOF: optimize thresholds on continuous score (1 + sum(p))

    oof_scores = expected_score_from_ordinal_probs(oof_p)
    thr, best_q = optimize_thresholds_qwk(oof_scores, y_1_4, n_iter=40, step=0.02)
    oof_pred_thr = apply_thresholds(oof_scores, thr)

    print("\nBest thresholds:", thr)
    metrics("OOF (thresholded, from ordinal probs)", y_1_4, oof_pred_thr)

    # 4) Predict test with avg folds
    test_p = np.mean(np.stack(test_p_folds, axis=0), axis=0).astype(np.float32)
    test_scores = expected_score_from_ordinal_probs(test_p)
    test_pred_1_4 = apply_thresholds(test_scores, thr).astype(int)

    sub = pd.DataFrame({
        id_col: test_df[id_col].astype(str),
        target_col: test_pred_1_4
    })
    sub.to_csv("submission.csv", index=False)
    print("\nSaved: submission.csv")


if __name__ == "__main__":
    main()
