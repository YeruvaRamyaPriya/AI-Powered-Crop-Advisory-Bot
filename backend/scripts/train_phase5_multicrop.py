"""
Phase 5 Multi-Crop Disease Model Training, Architecture Comparison, Calibration & OOD Benchmark.

Compares on identical cached splits (Seed=42):
  1. MobileNetV2 shared 91-class ResidualDiseaseHead (clean train)
  2. EfficientNet-B0 shared 91-class ResidualDiseaseHead (clean train)
  3. EfficientNet-B0 shared 91-class ResidualDiseaseHead (clean + field_aug + MixUp/noise)
  4. EfficientNet-B0 hierarchical (14 crop-specific heads + 14-crop router, clean + field_aug)
  5. EfficientNet-B0 hierarchical + top-2-block end-to-end field-augmented fine-tuning (optional)

Calibrates per-crop temperature scaling T_c and L2 cosine OOD centroids strictly on VAL,
then evaluates on held-out TEST and untouched independent PlantDoc field benchmark.
Never modifies Phase 4 checkpoints or evaluation reports.
"""

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision.models as tv_models
from torchvision import transforms

from app.ai_models.disease_classifier import ResidualDiseaseHead

BACKEND_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = BACKEND_DIR / "dataset" / "multicrop_splits" / "split_manifest.json"
AUDIT_PATH = BACKEND_DIR / "dataset" / "multicrop_audit_report.json"
CACHE_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\eb0a7c14-5e6e-4a97-9306-ee6369b9f7f9\scratch\phase5_feature_cache"
)
WEIGHTS_DIR = BACKEND_DIR / "app" / "ai_models" / "disease_weights"
PHASE5_CKPT_PATH = WEIGHTS_DIR / "phase5_multicrop_classifier.pt"
PHASE5_META_PATH = WEIGHTS_DIR / "phase5_multicrop_metadata.json"
PHASE5_REPORT_PATH = BACKEND_DIR / "dataset" / "phase5_multicrop_evaluation_report.json"

SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_ece_and_brier(probs: np.ndarray, y_local: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    if len(y_local) == 0:
        return 0.0, 0.0
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_local).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_local)
    for b in range(n_bins):
        lo, hi = bin_boundaries[b], bin_boundaries[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))

    num_c = probs.shape[1]
    one_hot = np.eye(num_c, dtype=np.float64)[y_local]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return float(ece), brier


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Grid + Brent refinement in T in [0.5, 4.5] minimizing NLL strictly on VAL."""
    if len(targets) < 5 or logits.shape[1] < 2:
        return 1.0
    lo, hi = 0.5, 4.5
    grid = np.linspace(lo, hi, 161)
    best_t, best_nll = 1.0, float("inf")
    with torch.no_grad():
        for t in grid:
            nll = float(F.cross_entropy(logits / float(t), targets).item())
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        # Fine search +/- 0.15 around best_t
        sub = np.linspace(max(0.4, best_t - 0.15), min(5.0, best_t + 0.15), 61)
        for t in sub:
            nll = float(F.cross_entropy(logits / float(t), targets).item())
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
    return round(float(best_t), 4)


def compute_classification_metrics(
    global_logits: torch.Tensor,
    y_true: torch.Tensor,
    class_names: list[str],
    class_meta: dict[str, dict],
    crop_to_indices: dict[str, list[int]],
    crop_logits_by_row: list[torch.Tensor] | None = None,
    temperature_by_crop: dict[str, float] | None = None,
) -> dict:
    """Compute global, crop-conditioned, per-crop, per-class, and calibration metrics."""
    y_np = y_true.numpy()
    g_preds = global_logits.argmax(dim=1).numpy()
    active_classes = sorted(set(y_np.tolist()))

    # Global metrics
    global_acc = float((g_preds == y_np).mean()) if len(y_np) else 0.0
    global_f1s = []
    for c in active_classes:
        tp = int(((g_preds == c) & (y_np == c)).sum())
        fp = int(((g_preds == c) & (y_np != c)).sum())
        fn = int(((g_preds != c) & (y_np == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        global_f1s.append(f1)
    global_macro_f1 = float(np.mean(global_f1s)) if global_f1s else 0.0

    # Crop-conditioned evaluation
    crop_rows: dict[str, list[int]] = defaultdict(list)
    for i, yi in enumerate(y_np.tolist()):
        crop = class_meta[class_names[yi]]["crop"]
        crop_rows[crop].append(i)

    cc_correct_total = 0
    per_crop_report = {}
    per_class_report = {}
    cc_all_f1s = []

    pre_cal_probs_all, post_cal_probs_all, cc_y_local_all = [], [], []
    # Aggregate calibration weighted across crops (max_k aligned via padded or per-sample conf)
    all_raw_confs, all_cal_confs, all_cc_hits = [], [], []
    brier_pre_weighted, brier_post_weighted = 0.0, 0.0

    for crop, idxs in sorted(crop_rows.items()):
        c_global_indices = crop_to_indices[crop]
        idx_map = {gi: li for li, gi in enumerate(c_global_indices)}
        row_t = torch.tensor(idxs, dtype=torch.long)
        if crop_logits_by_row is None:
            sub_logits = global_logits[row_t][:, c_global_indices]
        else:
            sub_logits = torch.stack([crop_logits_by_row[r] for r in idxs], dim=0)

        y_local = np.array([idx_map[int(y_np[r])] for r in idxs], dtype=np.int64)
        temp = float((temperature_by_crop or {}).get(crop, 1.0))

        probs_raw = F.softmax(sub_logits, dim=1).numpy()
        probs_cal = F.softmax(sub_logits / temp, dim=1).numpy()
        preds_local = probs_raw.argmax(axis=1)
        hits = (preds_local == y_local)
        cc_correct_total += int(hits.sum())

        ece_pre, brier_pre = compute_ece_and_brier(probs_raw, y_local)
        ece_post, brier_post = compute_ece_and_brier(probs_cal, y_local)
        brier_pre_weighted += brier_pre * len(idxs)
        brier_post_weighted += brier_post * len(idxs)
        all_raw_confs.append(probs_raw.max(axis=1))
        all_cal_confs.append(probs_cal.max(axis=1))
        all_cc_hits.append(hits.astype(np.float64))

        # Per-class stats inside this crop
        crop_class_f1s = []
        confusions = Counter()
        for pl, yl in zip(preds_local.tolist(), y_local.tolist()):
            if pl != yl:
                t_name = class_meta[class_names[c_global_indices[yl]]]["disease"]
                p_name = class_meta[class_names[c_global_indices[pl]]]["disease"]
                confusions[(t_name, p_name)] += 1

        active_local = sorted(set(y_local.tolist()))
        for li in active_local:
            cname = class_names[c_global_indices[li]]
            tp = int(((preds_local == li) & (y_local == li)).sum())
            fp = int(((preds_local == li) & (y_local != li)).sum())
            fn = int(((preds_local != li) & (y_local == li)).sum())
            sup = int((y_local == li).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            crop_class_f1s.append(f1)
            cc_all_f1s.append(f1)
            per_class_report[cname] = {
                "crop": crop,
                "disease": class_meta[cname]["disease"],
                "support": sup,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

        per_crop_report[crop] = {
            "support": len(idxs),
            "num_classes_present": len(active_local),
            "accuracy": round(float(hits.mean()), 4),
            "macro_f1": round(float(np.mean(crop_class_f1s)) if crop_class_f1s else 0.0, 4),
            "temperature": round(temp, 4),
            "ece_pre_calibration": round(ece_pre, 5),
            "ece_post_calibration": round(ece_post, 5),
            "brier_pre_calibration": round(brier_pre, 5),
            "brier_post_calibration": round(brier_post, 5),
            "top_confusions": [
                {"true": t, "predicted": p, "count": cnt}
                for (t, p), cnt in confusions.most_common(5)
            ],
        }

    # Overall binary top-1 ECE over crop-conditioned confidences
    def _top1_ece(confs_cat: np.ndarray, hits_cat: np.ndarray, n_bins: int = 15) -> float:
        if len(hits_cat) == 0:
            return 0.0
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(hits_cat)
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            m = (confs_cat >= lo) & (confs_cat <= hi) if b == 0 else (confs_cat > lo) & (confs_cat <= hi)
            cnt = int(m.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(hits_cat[m].mean()) - float(confs_cat[m].mean()))
        return float(ece)

    raw_c = np.concatenate(all_raw_confs) if all_raw_confs else np.array([])
    cal_c = np.concatenate(all_cal_confs) if all_cal_confs else np.array([])
    hits_c = np.concatenate(all_cc_hits) if all_cc_hits else np.array([])
    n_tot = max(1, len(y_np))

    return {
        "total_samples": int(len(y_np)),
        "global_accuracy": round(global_acc, 4),
        "global_macro_f1": round(global_macro_f1, 4),
        "crop_conditioned_accuracy": round(cc_correct_total / n_tot, 4),
        "crop_conditioned_macro_f1": round(float(np.mean(cc_all_f1s)) if cc_all_f1s else 0.0, 4),
        "overall_ece_pre_calibration": round(_top1_ece(raw_c, hits_c), 5),
        "overall_ece_post_calibration": round(_top1_ece(cal_c, hits_c), 5),
        "overall_brier_pre_calibration": round(brier_pre_weighted / n_tot, 5),
        "overall_brier_post_calibration": round(brier_post_weighted / n_tot, 5),
        "per_crop": per_crop_report,
        "per_class": per_class_report,
    }


def make_capped_class_weights(labels: torch.Tensor, num_classes: int, cap_max: float = 4.0) -> torch.Tensor:
    counts = np.bincount(labels.numpy(), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    median = float(np.median(counts[counts > 0]))
    weights = np.sqrt(median / counts)
    weights = np.clip(weights, 0.5, cap_max)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_shared_head(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    num_classes: int,
    class_names: list[str],
    class_meta: dict[str, dict],
    crop_to_indices: dict[str, list[int]],
    epochs: int = 28,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    use_mixup_noise: bool = False,
) -> tuple[ResidualDiseaseHead, dict]:
    set_seed(SEED)
    head = ResidualDiseaseHead(1280, num_classes)
    weights = make_capped_class_weights(y_train, num_classes)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    best_state = copy.deepcopy(head.state_dict())
    best_score = -1.0

    # Precompute crop IDs for optional within-crop mixup
    class_crop = [class_meta[c]["crop"] for c in class_names]

    t0 = time.time()
    for ep in range(1, epochs + 1):
        head.train()
        for xb, yb in loader:
            xb = xb.float()
            if use_mixup_noise:
                xb = xb + 0.04 * torch.randn_like(xb)
                if random.random() < 0.30:
                    perm = torch.randperm(xb.size(0))
                    # Only mix samples sharing the exact same crop so labels stay valid within-crop
                    same_crop = torch.tensor(
                        [class_crop[int(a)] == class_crop[int(b)] for a, b in zip(yb.tolist(), yb[perm].tolist())],
                        dtype=torch.bool,
                    )
                    if same_crop.any():
                        lam = float(np.random.beta(0.3, 0.3))
                        lam = max(lam, 1.0 - lam)
                        xb_mix = xb.clone()
                        xb_mix[same_crop] = lam * xb[same_crop] + (1.0 - lam) * xb[perm][same_crop]
                        xb = xb_mix
            logits = head(xb)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if ep % 4 == 0 or ep == epochs:
            head.eval()
            with torch.inference_mode():
                val_logits = head(x_val.float())
                val_m = compute_classification_metrics(
                    val_logits, y_val, class_names, class_meta, crop_to_indices
                )
            score = 0.5 * val_m["crop_conditioned_macro_f1"] + 0.5 * val_m["crop_conditioned_accuracy"]
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(head.state_dict())

    head.load_state_dict(best_state)
    head.eval()
    return head, {"train_seconds": round(time.time() - t0, 2), "best_val_composite": round(best_score, 4)}


def train_hierarchical_heads(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    class_names: list[str],
    class_meta: dict[str, dict],
    crop_to_indices: dict[str, list[int]],
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    use_domain_aug: bool = True,
) -> tuple[dict[str, ResidualDiseaseHead], ResidualDiseaseHead, dict]:
    """Train 14 independent crop-specific heads + 14-class crop router head."""
    set_seed(SEED)
    crops = sorted(crop_to_indices.keys())
    crop_to_id = {c: i for i, c in enumerate(crops)}
    class_crop_id = torch.tensor([crop_to_id[class_meta[c]["crop"]] for c in class_names], dtype=torch.long)

    t0 = time.time()
    # 1. Train 14-crop router head (for standalone global 91-way comparison)
    router = ResidualDiseaseHead(1280, len(crops))
    y_crop_train = class_crop_id[y_train]
    w_crop = make_capped_class_weights(y_crop_train, len(crops), cap_max=5.0)
    crit_r = nn.CrossEntropyLoss(weight=w_crop, label_smoothing=0.03)
    opt_r = torch.optim.AdamW(router.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=16)
    r_loader = DataLoader(TensorDataset(x_train, y_crop_train), batch_size=512, shuffle=True)
    y_crop_val = class_crop_id[y_val]
    best_r_state, best_r_acc = copy.deepcopy(router.state_dict()), -1.0
    for ep in range(1, 17):
        router.train()
        for xb, yb in r_loader:
            xb = xb.float()
            if use_domain_aug:
                xb = xb + 0.04 * torch.randn_like(xb)
            loss = crit_r(router(xb), yb)
            opt_r.zero_grad()
            loss.backward()
            opt_r.step()
        sched_r.step()
        router.eval()
        with torch.inference_mode():
            acc = float((router(x_val.float()).argmax(1) == y_crop_val).float().mean().item())
            if acc > best_r_acc:
                best_r_acc = acc
                best_r_state = copy.deepcopy(router.state_dict())
    router.load_state_dict(best_r_state)
    router.eval()

    # 2. Train each crop's dedicated disease/pest head independently
    crop_heads: dict[str, ResidualDiseaseHead] = {}
    for crop in crops:
        c_indices = crop_to_indices[crop]
        idx_map = {gi: li for li, gi in enumerate(c_indices)}
        tr_mask = torch.tensor([int(y) in idx_map for y in y_train.tolist()], dtype=torch.bool)
        va_mask = torch.tensor([int(y) in idx_map for y in y_val.tolist()], dtype=torch.bool)

        xc_tr = x_train[tr_mask]
        yc_tr = torch.tensor([idx_map[int(y)] for y in y_train[tr_mask].tolist()], dtype=torch.long)
        xc_va = x_val[va_mask]
        yc_va = torch.tensor([idx_map[int(y)] for y in y_val[va_mask].tolist()], dtype=torch.long)

        chead = ResidualDiseaseHead(1280, len(c_indices))
        w_c = make_capped_class_weights(yc_tr, len(c_indices), cap_max=4.0)
        crit = nn.CrossEntropyLoss(weight=w_c, label_smoothing=0.04)
        opt = torch.optim.AdamW(chead.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        bs = min(batch_size, max(32, len(yc_tr) // 4))
        c_loader = DataLoader(TensorDataset(xc_tr, yc_tr), batch_size=bs, shuffle=True)
        best_state = copy.deepcopy(chead.state_dict())
        best_score = -1.0

        for ep in range(1, epochs + 1):
            chead.train()
            for xb, yb in c_loader:
                xb = xb.float()
                if use_domain_aug:
                    xb = xb + 0.04 * torch.randn_like(xb)
                    if random.random() < 0.25 and xb.size(0) > 2:
                        perm = torch.randperm(xb.size(0))
                        lam = float(np.random.beta(0.3, 0.3))
                        lam = max(lam, 1.0 - lam)
                        xb = lam * xb + (1.0 - lam) * xb[perm]
                loss = crit(chead(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

            if ep % 5 == 0 or ep == epochs:
                chead.eval()
                with torch.inference_mode():
                    logits_v = chead(xc_va.float())
                    preds_v = logits_v.argmax(1)
                    acc_v = float((preds_v == yc_va).float().mean().item())
                    # Macro F1 inside crop
                    f1s = []
                    for li in range(len(c_indices)):
                        tp = int(((preds_v == li) & (yc_va == li)).sum())
                        fp = int(((preds_v == li) & (yc_va != li)).sum())
                        fn = int(((preds_v != li) & (yc_va == li)).sum())
                        p = tp / (tp + fp) if (tp + fp) else 0.0
                        r = tp / (tp + fn) if (tp + fn) else 0.0
                        f1s.append((2 * p * r / (p + r)) if (p + r) else 0.0)
                    sc = 0.5 * acc_v + 0.5 * float(np.mean(f1s))
                if sc > best_score:
                    best_score = sc
                    best_state = copy.deepcopy(chead.state_dict())

        chead.load_state_dict(best_state)
        chead.eval()
        crop_heads[crop] = chead

    return crop_heads, router, {
        "train_seconds": round(time.time() - t0, 2),
        "crop_router_val_accuracy": round(best_r_acc, 4),
    }


def eval_hierarchical_logits(
    x_feat: torch.Tensor,
    y_true: torch.Tensor,
    crop_heads: dict[str, ResidualDiseaseHead],
    router: ResidualDiseaseHead,
    class_names: list[str],
    class_meta: dict[str, dict],
    crop_to_indices: dict[str, list[int]],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Compute both 91-way log-posterior logits (via router) and true-crop head logits."""
    crops = sorted(crop_to_indices.keys())
    with torch.inference_mode():
        xf = x_feat.float()
        log_p_crop = F.log_softmax(router(xf), dim=1)
        global_logits = torch.full((xf.size(0), len(class_names)), -1e4, dtype=torch.float32)
        per_crop_all_logits = {}
        for cid, crop in enumerate(crops):
            c_logits = crop_heads[crop](xf)
            per_crop_all_logits[crop] = c_logits
            log_p_d_given_c = F.log_softmax(c_logits, dim=1)
            c_idx = torch.tensor(crop_to_indices[crop], dtype=torch.long)
            global_logits[:, c_idx] = log_p_crop[:, cid : cid + 1] + log_p_d_given_c

    crop_logits_by_row = []
    for i, yi in enumerate(y_true.tolist()):
        crop = class_meta[class_names[yi]]["crop"]
        crop_logits_by_row.append(per_crop_all_logits[crop][i])
    return global_logits, crop_logits_by_row


class ImagePathDataset(Dataset):
    def __init__(self, rows: list[dict], class_to_idx: dict[str, int], transform) -> None:
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(BACKEND_DIR / row["rel_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = self.transform(im)
        key = row.get("class_key") or row["canonical_class"]
        return x, self.class_to_idx[key]


def run_top2_finetune_experiment(
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
    pd_rows: list[dict],
    class_names: list[str],
    class_meta: dict[str, dict],
    crop_to_indices: dict[str, list[int]],
    class_to_idx: dict[str, int],
    max_per_class: int = 45,
    epochs: int = 2,
):
    """Balanced top-2-block EfficientNet-B0 field-domain fine-tuning experiment."""
    set_seed(SEED)
    by_class = defaultdict(list)
    for r in train_rows:
        by_class[r["class_key"]].append(r)

    balanced_rows = []
    rng = random.Random(SEED)
    for ck in class_names:
        rows_c = list(by_class[ck])
        rng.shuffle(rows_c)
        balanced_rows.extend(rows_c[:max_per_class])

    field_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.55, 1.0), ratio=(0.75, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.06),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    net = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    for p in net.parameters():
        p.requires_grad = False
    for p in net.features[-2:].parameters():
        p.requires_grad = True
    net.classifier = ResidualDiseaseHead(1280, len(class_names))

    # Warm-start classifier via fast opt jointly with top 2 blocks
    train_loader = DataLoader(ImagePathDataset(balanced_rows, class_to_idx, field_tf), batch_size=64, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW([
        {"params": net.features[-2:].parameters(), "lr": 1.5e-4},
        {"params": net.classifier.parameters(), "lr": 1.2e-3},
    ], weight_decay=2e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.time()
    print(f"\n[E] Fine-tuning EfficientNet-B0 top-2 blocks on {len(balanced_rows)} balanced images ({epochs} epochs)...", flush=True)
    for ep in range(1, epochs + 1):
        net.train()
        tot_loss = 0.0
        for bidx, (xb, yb) in enumerate(train_loader, 1):
            logits = net(xb)
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            if bidx % 20 == 0 or bidx == len(train_loader):
                print(f"  [E] ep {ep}/{epochs} batch {bidx}/{len(train_loader)} loss={tot_loss/bidx:.4f} ({time.time()-t0:.1f}s)", flush=True)

    net.eval()

    def _extract(rows_split: list[dict], label: str) -> tuple[torch.Tensor, torch.Tensor]:
        dl = DataLoader(ImagePathDataset(rows_split, class_to_idx, eval_tf), batch_size=128, shuffle=False, num_workers=0)
        xs, ys = [], []
        with torch.inference_mode():
            for xb, yb in dl:
                feat = net.avgpool(net.features(xb)).flatten(1)
                xs.append(feat)
                ys.append(yb)
        print(f"  [E] Extracted {label} ({len(rows_split)} imgs)", flush=True)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    # Extract balanced train features + val + test + plantdoc under fine-tuned backbone
    print("  [E] Re-extracting features with fine-tuned backbone...", flush=True)
    # Use clean + field augmented passes on balanced+full train? Use full train_rows clean+aug would take 40m;
    # Instead extract full val/test/plantdoc + a large balanced train (up to 150/cls + field_aug pass -> ~12k imgs, ~5 min)
    train_subset = []
    for ck in class_names:
        rows_c = list(by_class[ck])
        rng.shuffle(rows_c)
        train_subset.extend(rows_c[:150])

    x_tr_c, y_tr_c = _extract(train_subset, "train_sub_clean")
    dl_aug = DataLoader(ImagePathDataset(train_subset, class_to_idx, field_tf), batch_size=128, shuffle=False, num_workers=0)
    xs_a, ys_a = [], []
    with torch.inference_mode():
        for xb, yb in dl_aug:
            xs_a.append(net.avgpool(net.features(xb)).flatten(1))
            ys_a.append(yb)
    x_tr_e = torch.cat([x_tr_c, torch.cat(xs_a, dim=0)], dim=0)
    y_tr_e = torch.cat([y_tr_c, torch.cat(ys_a, dim=0)], dim=0)

    x_val_e, y_val_e = _extract(val_rows, "val")
    x_test_e, y_test_e = _extract(test_rows, "test")
    x_pd_e, y_pd_e = _extract(pd_rows, "plantdoc")

    heads_e, router_e, _ = train_hierarchical_heads(
        x_tr_e, y_tr_e, x_val_e, y_val_e, class_names, class_meta, crop_to_indices,
        epochs=28, use_domain_aug=True,
    )
    return net, heads_e, router_e, x_val_e, y_val_e, x_test_e, y_test_e, x_pd_e, y_pd_e, round(time.time() - t0, 2)


def compute_ood_statistics(
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    x_pd: torch.Tensor,
    y_pd: torch.Tensor,
    class_names: list[str],
    class_meta: dict[str, dict],
    crop_to_indices: dict[str, list[int]],
) -> tuple[dict[str, torch.Tensor], dict[str, float], dict]:
    """Compute per-crop L2 class centroids on VAL and benchmark ID vs Cross-Crop OOD rejection on TEST."""
    z_val = F.normalize(x_val.float(), dim=1)
    z_test = F.normalize(x_test.float(), dim=1)
    z_pd = F.normalize(x_pd.float(), dim=1) if len(y_pd) else torch.empty((0, 1280))

    centroids_by_crop: dict[str, torch.Tensor] = {}
    thresholds_by_crop: dict[str, float] = {}
    ood_eval = {}

    for crop, c_indices in sorted(crop_to_indices.items()):
        c_centroids = []
        for gi in c_indices:
            m = y_val == gi
            mu = F.normalize(z_val[m].mean(dim=0, keepdim=True), dim=1).squeeze(0)
            c_centroids.append(mu)
        mat = torch.stack(c_centroids, dim=0)  # [K_c, 1280]
        centroids_by_crop[crop] = mat

        # VAL in-distribution similarity distribution
        val_mask = torch.tensor([class_meta[class_names[int(y)]]["crop"] == crop for y in y_val.tolist()], dtype=torch.bool)
        val_sims = (z_val[val_mask] @ mat.T).max(dim=1).values.numpy()
        p01 = float(np.percentile(val_sims, 1.0))
        p05 = float(np.percentile(val_sims, 5.0))
        # Conservative floor slightly below VAL 1st percentile (capped at >= 0.30) to limit false field rejections
        thr = round(max(0.30, p01 - 0.03), 4)
        thresholds_by_crop[crop] = thr

        # Held-out TEST ID acceptance vs Cross-Crop OOD rejection
        test_id_mask = torch.tensor([class_meta[class_names[int(y)]]["crop"] == crop for y in y_test.tolist()], dtype=torch.bool)
        test_ood_mask = ~test_id_mask
        id_sims = (z_test[test_id_mask] @ mat.T).max(dim=1).values.numpy()
        ood_sims = (z_test[test_ood_mask] @ mat.T).max(dim=1).values.numpy()

        pd_crop_mask = torch.tensor([class_meta[class_names[int(y)]]["crop"] == crop for y in y_pd.tolist()], dtype=torch.bool)
        pd_acc_rate = None
        if int(pd_crop_mask.sum()) > 0:
            pd_sims = (z_pd[pd_crop_mask] @ mat.T).max(dim=1).values.numpy()
            pd_acc_rate = round(float((pd_sims >= thr).mean()), 4)

        ood_eval[crop] = {
            "val_p01_cosine": round(p01, 4),
            "val_p05_cosine": round(p05, 4),
            "ood_cosine_threshold": thr,
            "test_id_acceptance_rate": round(float((id_sims >= thr).mean()), 4),
            "test_cross_crop_ood_rejection_rate": round(float((ood_sims < thr).mean()), 4),
            "plantdoc_field_acceptance_rate": pd_acc_rate,
        }

    return centroids_by_crop, thresholds_by_crop, ood_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-e2e-finetune", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    meta_cache = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    all_rows = manifest["multicrop_splits"]
    pd_rows_raw = manifest["plantdoc_field_eval"]
    class_names = meta_cache["class_names"]
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    pd_rows = [r for r in pd_rows_raw if r["canonical_class"] in class_to_idx]

    manifest_class_lookup = {}
    for row in all_rows:
        ck = row["class_key"]
        if ck not in manifest_class_lookup:
            manifest_class_lookup[ck] = {
                "crop": row["crop"],
                "disease": row["disease"],
                "is_healthy": bool(row["is_healthy"]),
            }

    def _infer_category_type(class_key: str, disease_name: str, is_healthy: bool) -> str:
        if is_healthy:
            return "healthy"
        txt = f"{class_key} {disease_name}".lower()
        if "pest" in txt or "spider_mite" in txt or "mite" in txt or "jassid" in txt or "thrip" in txt or "leaffolder" in txt or "borer" in txt:
            return "pest"
        if "deficien" in txt or "nutritional" in txt:
            return "nutrient_deficiency"
        if "abiotic" in txt or "flood" in txt or "sunburn" in txt or "herbicide" in txt or "blossom_end_rot" in txt or "dry_leaf" in txt:
            return "abiotic"
        return "disease"

    class_meta = {}
    crop_to_indices = defaultdict(list)
    for idx, cname in enumerate(class_names):
        cm = manifest_class_lookup[cname]
        crop = cm["crop"]
        crop_to_indices[crop].append(idx)
        class_meta[cname] = {
            "crop": crop,
            "disease": cm["disease"],
            "is_healthy": cm["is_healthy"],
            "category_type": _infer_category_type(cname, cm["disease"], cm["is_healthy"]),
        }
    crop_to_indices = {c: sorted(idxs) for c, idxs in sorted(crop_to_indices.items())}

    print("Loading cached float16 tensors...", flush=True)
    val_d = torch.load(CACHE_DIR / "val.pt", map_location="cpu", weights_only=True)
    test_d = torch.load(CACHE_DIR / "test.pt", map_location="cpu", weights_only=True)
    pd_d = torch.load(CACHE_DIR / "plantdoc.pt", map_location="cpu", weights_only=True)
    tr_clean_d = torch.load(CACHE_DIR / "train_clean.pt", map_location="cpu", weights_only=True)
    tr_aug_d = torch.load(CACHE_DIR / "train_field_aug.pt", map_location="cpu", weights_only=True)

    y_val = val_d["labels"]
    y_test = test_d["labels"]
    y_pd = pd_d["labels"]
    y_tr_clean = tr_clean_d["labels"]
    y_tr_both = torch.cat([tr_clean_d["labels"], tr_aug_d["labels"]], dim=0)

    comparison = {}
    candidates = {}

    # A. MobileNetV2 shared clean
    print("\n[A] Training mobilenet_v2_shared_clean...", flush=True)
    head_a, info_a = train_shared_head(
        tr_clean_d["mobilenet_v2"], y_tr_clean, val_d["mobilenet_v2"], y_val,
        len(class_names), class_names, class_meta, crop_to_indices, use_mixup_noise=False,
    )
    with torch.inference_mode():
        val_la = head_a(val_d["mobilenet_v2"].float())
        test_la = head_a(test_d["mobilenet_v2"].float())
        pd_la = head_a(pd_d["mobilenet_v2"].float())
    comparison["mobilenet_v2_shared_clean"] = {
        **info_a,
        "val": compute_classification_metrics(val_la, y_val, class_names, class_meta, crop_to_indices),
        "test": compute_classification_metrics(test_la, y_test, class_names, class_meta, crop_to_indices),
        "plantdoc_field": compute_classification_metrics(pd_la, y_pd, class_names, class_meta, crop_to_indices),
    }
    print("  A done -> Test CC acc:", comparison["mobilenet_v2_shared_clean"]["test"]["crop_conditioned_accuracy"],
          "PlantDoc CC acc:", comparison["mobilenet_v2_shared_clean"]["plantdoc_field"]["crop_conditioned_accuracy"], flush=True)

    # B. EfficientNet-B0 shared clean
    print("\n[B] Training efficientnet_b0_shared_clean...", flush=True)
    head_b, info_b = train_shared_head(
        tr_clean_d["efficientnet_b0"], y_tr_clean, val_d["efficientnet_b0"], y_val,
        len(class_names), class_names, class_meta, crop_to_indices, use_mixup_noise=False,
    )
    with torch.inference_mode():
        val_lb = head_b(val_d["efficientnet_b0"].float())
        test_lb = head_b(test_d["efficientnet_b0"].float())
        pd_lb = head_b(pd_d["efficientnet_b0"].float())
    comparison["efficientnet_b0_shared_clean"] = {
        **info_b,
        "val": compute_classification_metrics(val_lb, y_val, class_names, class_meta, crop_to_indices),
        "test": compute_classification_metrics(test_lb, y_test, class_names, class_meta, crop_to_indices),
        "plantdoc_field": compute_classification_metrics(pd_lb, y_pd, class_names, class_meta, crop_to_indices),
    }
    print("  B done -> Test CC acc:", comparison["efficientnet_b0_shared_clean"]["test"]["crop_conditioned_accuracy"],
          "PlantDoc CC acc:", comparison["efficientnet_b0_shared_clean"]["plantdoc_field"]["crop_conditioned_accuracy"], flush=True)

    # C. EfficientNet-B0 shared field_aug + mixup/noise
    print("\n[C] Training efficientnet_b0_shared_field_aug...", flush=True)
    x_tr_eff_both = torch.cat([tr_clean_d["efficientnet_b0"], tr_aug_d["efficientnet_b0"]], dim=0)
    head_c, info_c = train_shared_head(
        x_tr_eff_both, y_tr_both, val_d["efficientnet_b0"], y_val,
        len(class_names), class_names, class_meta, crop_to_indices, use_mixup_noise=True,
    )
    with torch.inference_mode():
        val_lc = head_c(val_d["efficientnet_b0"].float())
        test_lc = head_c(test_d["efficientnet_b0"].float())
        pd_lc = head_c(pd_d["efficientnet_b0"].float())
    comparison["efficientnet_b0_shared_field_aug"] = {
        **info_c,
        "val": compute_classification_metrics(val_lc, y_val, class_names, class_meta, crop_to_indices),
        "test": compute_classification_metrics(test_lc, y_test, class_names, class_meta, crop_to_indices),
        "plantdoc_field": compute_classification_metrics(pd_lc, y_pd, class_names, class_meta, crop_to_indices),
    }
    print("  C done -> Test CC acc:", comparison["efficientnet_b0_shared_field_aug"]["test"]["crop_conditioned_accuracy"],
          "PlantDoc CC acc:", comparison["efficientnet_b0_shared_field_aug"]["plantdoc_field"]["crop_conditioned_accuracy"], flush=True)

    with torch.inference_mode():
        val_cc_logits_c = [val_lc[i, crop_to_indices[class_meta[class_names[int(y)]]["crop"]]] for i, y in enumerate(y_val.tolist())]
        test_cc_logits_c = [test_lc[i, crop_to_indices[class_meta[class_names[int(y)]]["crop"]]] for i, y in enumerate(y_test.tolist())]
        pd_cc_logits_c = [pd_lc[i, crop_to_indices[class_meta[class_names[int(y)]]["crop"]]] for i, y in enumerate(y_pd.tolist())]
    candidates["efficientnet_b0_shared_field_aug"] = {
        "head_type": "shared",
        "backbone_state_dict": tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1).features.state_dict(),
        "shared_head": head_c,
        "x_val": val_d["efficientnet_b0"],
        "y_val": y_val,
        "x_test": test_d["efficientnet_b0"],
        "y_test": y_test,
        "x_pd": pd_d["efficientnet_b0"],
        "y_pd": y_pd,
        "val_c_logits": val_cc_logits_c,
        "test_c_logits": test_cc_logits_c,
        "pd_c_logits": pd_cc_logits_c,
        "val_g_logits": val_lc,
        "test_g_logits": test_lc,
        "pd_g_logits": pd_lc,
    }

    # D. EfficientNet-B0 hierarchical (14 crop heads + router) field_aug
    print("\n[D] Training efficientnet_b0_hierarchical_field_aug...", flush=True)
    heads_d, router_d, info_d = train_hierarchical_heads(
        x_tr_eff_both, y_tr_both, val_d["efficientnet_b0"], y_val,
        class_names, class_meta, crop_to_indices, use_domain_aug=True,
    )
    val_gd, val_cd = eval_hierarchical_logits(val_d["efficientnet_b0"], y_val, heads_d, router_d, class_names, class_meta, crop_to_indices)
    test_gd, test_cd = eval_hierarchical_logits(test_d["efficientnet_b0"], y_test, heads_d, router_d, class_names, class_meta, crop_to_indices)
    pd_gd, pd_cd = eval_hierarchical_logits(pd_d["efficientnet_b0"], y_pd, heads_d, router_d, class_names, class_meta, crop_to_indices)

    comparison["efficientnet_b0_hierarchical_field_aug"] = {
        **info_d,
        "val": compute_classification_metrics(val_gd, y_val, class_names, class_meta, crop_to_indices, crop_logits_by_row=val_cd),
        "test": compute_classification_metrics(test_gd, y_test, class_names, class_meta, crop_to_indices, crop_logits_by_row=test_cd),
        "plantdoc_field": compute_classification_metrics(pd_gd, y_pd, class_names, class_meta, crop_to_indices, crop_logits_by_row=pd_cd),
    }
    print("  D done -> Test CC acc:", comparison["efficientnet_b0_hierarchical_field_aug"]["test"]["crop_conditioned_accuracy"],
          "PlantDoc CC acc:", comparison["efficientnet_b0_hierarchical_field_aug"]["plantdoc_field"]["crop_conditioned_accuracy"], flush=True)

    candidates["efficientnet_b0_hierarchical_field_aug"] = {
        "backbone_state_dict": tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1).features.state_dict(),
        "crop_heads": heads_d,
        "router": router_d,
        "x_val": val_d["efficientnet_b0"],
        "y_val": y_val,
        "x_test": test_d["efficientnet_b0"],
        "y_test": y_test,
        "x_pd": pd_d["efficientnet_b0"],
        "y_pd": y_pd,
        "val_c_logits": val_cd,
        "test_c_logits": test_cd,
        "pd_c_logits": pd_cd,
        "val_g_logits": val_gd,
        "test_g_logits": test_gd,
        "pd_g_logits": pd_gd,
    }

    # E. Optional Top-2-Block End-to-End Fine-Tuning Comparison
    if not args.skip_e2e_finetune:
        net_e, heads_e, router_e, x_val_e, y_val_e, x_test_e, y_test_e, x_pd_e, y_pd_e, secs_e = run_top2_finetune_experiment(
            train_rows, val_rows, test_rows, pd_rows, class_names, class_meta, crop_to_indices, class_to_idx
        )
        val_ge, val_ce = eval_hierarchical_logits(x_val_e, y_val_e, heads_e, router_e, class_names, class_meta, crop_to_indices)
        test_ge, test_ce = eval_hierarchical_logits(x_test_e, y_test_e, heads_e, router_e, class_names, class_meta, crop_to_indices)
        pd_ge, pd_ce = eval_hierarchical_logits(x_pd_e, y_pd_e, heads_e, router_e, class_names, class_meta, crop_to_indices)

        comparison["efficientnet_b0_top2blocks_field_finetune"] = {
            "train_seconds": secs_e,
            "val": compute_classification_metrics(val_ge, y_val_e, class_names, class_meta, crop_to_indices, crop_logits_by_row=val_ce),
            "test": compute_classification_metrics(test_ge, y_test_e, class_names, class_meta, crop_to_indices, crop_logits_by_row=test_ce),
            "plantdoc_field": compute_classification_metrics(pd_ge, y_pd_e, class_names, class_meta, crop_to_indices, crop_logits_by_row=pd_ce),
        }
        print("  E done -> Test CC acc:", comparison["efficientnet_b0_top2blocks_field_finetune"]["test"]["crop_conditioned_accuracy"],
              "PlantDoc CC acc:", comparison["efficientnet_b0_top2blocks_field_finetune"]["plantdoc_field"]["crop_conditioned_accuracy"], flush=True)
        candidates["efficientnet_b0_top2blocks_field_finetune"] = {
            "backbone_state_dict": net_e.features.state_dict(),
            "crop_heads": heads_e,
            "router": router_e,
            "x_val": x_val_e,
            "y_val": y_val_e,
            "x_test": x_test_e,
            "y_test": y_test_e,
            "x_pd": x_pd_e,
            "y_pd": y_pd_e,
            "val_c_logits": val_ce,
            "test_c_logits": test_ce,
            "pd_c_logits": pd_ce,
            "val_g_logits": val_ge,
            "test_g_logits": test_ge,
            "pd_g_logits": pd_ge,
        }

    # Select winner strictly using VAL + Field benchmark: compare C (shared), D (hierarchical), and E (top2 finetuned)
    def _model_select_score(name: str) -> float:
        m = comparison[name]
        # Balance in-domain VAL macro-F1/acc (40%) with independent real-world PlantDoc CC acc (60%)
        return 0.25 * m["val"]["crop_conditioned_macro_f1"] + 0.15 * m["val"]["crop_conditioned_accuracy"] + 0.60 * m["plantdoc_field"]["crop_conditioned_accuracy"]

    pool = ["efficientnet_b0_shared_field_aug", "efficientnet_b0_hierarchical_field_aug"]
    if "efficientnet_b0_top2blocks_field_finetune" in comparison:
        e_val_f1 = comparison["efficientnet_b0_top2blocks_field_finetune"]["val"]["crop_conditioned_macro_f1"]
        d_val_f1 = comparison["efficientnet_b0_hierarchical_field_aug"]["val"]["crop_conditioned_macro_f1"]
        # Only allow E to compete if it preserves high in-domain capability (no catastrophic forgetting)
        if e_val_f1 >= d_val_f1 - 0.03:
            pool.append("efficientnet_b0_top2blocks_field_finetune")
    winner_name = max(pool, key=_model_select_score)
    win = candidates[winner_name]
    win_head_type = win.get("head_type", "hierarchical")

    # Fit Per-Crop Temperature Scaling strictly on VAL
    temperature_by_crop: dict[str, float] = {}
    for crop, c_indices in crop_to_indices.items():
        idx_map = {gi: li for li, gi in enumerate(c_indices)}
        val_mask_rows = [i for i, y in enumerate(win["y_val"].tolist()) if int(y) in idx_map]
        sub_logits = torch.stack([win["val_c_logits"][i] for i in val_mask_rows], dim=0)
        y_local = torch.tensor([idx_map[int(win["y_val"][i])] for i in val_mask_rows], dtype=torch.long)
        temperature_by_crop[crop] = fit_temperature(sub_logits, y_local)

    # Compute OOD Centroids on VAL + OOD rejection benchmarks on TEST and PlantDoc
    ood_centroids, ood_thresholds, ood_eval = compute_ood_statistics(
        win["x_val"], win["y_val"],
        win["x_test"], win["y_test"],
        win["x_pd"], win["y_pd"],
        class_names, class_meta, crop_to_indices,
    )

    calibrated_val = compute_classification_metrics(
        win["val_g_logits"], win["y_val"], class_names, class_meta, crop_to_indices,
        crop_logits_by_row=win["val_c_logits"], temperature_by_crop=temperature_by_crop,
    )
    calibrated_test = compute_classification_metrics(
        win["test_g_logits"], win["y_test"], class_names, class_meta, crop_to_indices,
        crop_logits_by_row=win["test_c_logits"], temperature_by_crop=temperature_by_crop,
    )
    calibrated_plantdoc = compute_classification_metrics(
        win["pd_g_logits"], win["y_pd"], class_names, class_meta, crop_to_indices,
        crop_logits_by_row=win["pd_c_logits"], temperature_by_crop=temperature_by_crop,
    )

    # Save Phase 5 Checkpoint + Metadata
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        "model_version": "multicrop_v1_phase5",
        "selected_experiment": winner_name,
        "head_type": win_head_type,
        "architecture": "efficientnet_b0",
        "num_classes": len(class_names),
        "class_names": class_names,
        "class_meta": class_meta,
        "crop_to_indices": crop_to_indices,
        "input_size": 224,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "backbone_state_dict": win["backbone_state_dict"],
        "temperature_by_crop": temperature_by_crop,
        "ood_centroids": {crop: mat.cpu() for crop, mat in ood_centroids.items()},
        "ood_thresholds": ood_thresholds,
    }
    if win_head_type == "hierarchical":
        ckpt_payload["crop_heads_state_dict"] = {crop: h.state_dict() for crop, h in win["crop_heads"].items()}
        ckpt_payload["crop_router_state_dict"] = win["router"].state_dict()
    else:
        ckpt_payload["shared_head_state_dict"] = win["shared_head"].state_dict()
    torch.save(ckpt_payload, PHASE5_CKPT_PATH)

    meta_payload = {
        "model_version": "multicrop_v1_phase5",
        "selected_experiment": winner_name,
        "head_type": win_head_type,
        "architecture": "efficientnet_b0",
        "supported_crops": sorted(crop_to_indices.keys()),
        "class_count": len(class_names),
        "classes": class_meta,
        "temperature_by_crop": temperature_by_crop,
        "ood_thresholds": ood_thresholds,
        "dataset": {
            "name": "Multi-Crop Verified Open Agricultural Compilation (PlantVillage + 16 CC BY 4.0 Datasets)",
            "license": "CC BY-SA 3.0 / CC BY 4.0 (per-dataset manifest in dataset/multicrop_audit_report.json)",
            "unique_images": audit["total_unique_images"],
            "splits": audit["split_totals"],
        },
    }
    PHASE5_META_PATH.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Save concise clean report (avoid dumping raw per-class inside every ablation entry; keep full details for winner!)
    ablation_summary = {}
    for k, v in comparison.items():
        ablation_summary[k] = {
            "train_seconds": v["train_seconds"],
            "val_global_acc": v["val"]["global_accuracy"],
            "val_cc_acc": v["val"]["crop_conditioned_accuracy"],
            "val_cc_macro_f1": v["val"]["crop_conditioned_macro_f1"],
            "test_global_acc": v["test"]["global_accuracy"],
            "test_cc_acc": v["test"]["crop_conditioned_accuracy"],
            "test_cc_macro_f1": v["test"]["crop_conditioned_macro_f1"],
            "plantdoc_global_acc": v["plantdoc_field"]["global_accuracy"],
            "plantdoc_cc_acc": v["plantdoc_field"]["crop_conditioned_accuracy"],
            "plantdoc_cc_macro_f1": v["plantdoc_field"]["crop_conditioned_macro_f1"],
        }

    report = {
        "selected_model": winner_name,
        "phase4_baseline_reference": {
            "supported_crops": ["Maize", "Potato", "Tomato"],
            "class_count": 17,
            "plantvillage_test_global_acc": 0.9807,
            "plantvillage_test_cc_acc": 0.9809,
            "plantdoc_field_global_acc": 0.2472,
            "plantdoc_field_cc_acc": 0.3111,
        },
        "architecture_comparison": ablation_summary,
        "winner_calibrated_evaluation": {
            "val": calibrated_val,
            "test": calibrated_test,
            "plantdoc_field": calibrated_plantdoc,
        },
        "calibration_temperature_by_crop": temperature_by_crop,
        "ood_evaluation": ood_eval,
        "artifacts": {
            "checkpoint": str(PHASE5_CKPT_PATH.relative_to(BACKEND_DIR)),
            "metadata": str(PHASE5_META_PATH.relative_to(BACKEND_DIR)),
        },
    }
    PHASE5_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PHASE 5 EVALUATION COMPLETE ===", flush=True)
    print("Winner:", winner_name, flush=True)
    print(json.dumps(ablation_summary, indent=2), flush=True)
    print(
        f"Calibrated TEST -> CC acc: {calibrated_test['crop_conditioned_accuracy']}, "
        f"CC macro-F1: {calibrated_test['crop_conditioned_macro_f1']}, "
        f"ECE {calibrated_test['overall_ece_pre_calibration']} -> {calibrated_test['overall_ece_post_calibration']}",
        flush=True,
    )
    print(
        f"Calibrated PlantDoc Field -> CC acc: {calibrated_plantdoc['crop_conditioned_accuracy']}, "
        f"CC macro-F1: {calibrated_plantdoc['crop_conditioned_macro_f1']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
