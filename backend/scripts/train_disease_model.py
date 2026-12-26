from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision.models as tv_models
from torchvision import transforms

BACKEND_DIR = Path(__file__).resolve().parents[1]
SPLIT_MANIFEST_PATH = BACKEND_DIR / "dataset" / "disease_splits" / "split_manifest.json"
WEIGHTS_DIR = BACKEND_DIR / "app" / "ai_models" / "disease_weights"
CHECKPOINT_PATH = WEIGHTS_DIR / "disease_classifier.pt"
METADATA_PATH = WEIGHTS_DIR / "disease_metadata.json"
EVAL_REPORT_PATH = BACKEND_DIR / "dataset" / "disease_evaluation_report.json"

SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_DISEASE_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_DISEASE_MIN_MARGIN = 0.15


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ManifestImageDataset(Dataset):
    def __init__(self, rows: list[dict], class_to_idx: dict[str, int], transform) -> None:
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img_path = BACKEND_DIR / row["rel_path"]
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            tensor = self.transform(img)
        label_key = row.get("class_name") or row["canonical_class"]
        return tensor, self.class_to_idx[label_key]


class ResidualDiseaseHead(nn.Module):
    def __init__(self, in_features: int = 1280, num_classes: int = 17) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=0.30),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(p=0.20),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_backbone_and_head(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v2":
        weights = tv_models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.mobilenet_v2(weights=weights)
        model.classifier = ResidualDiseaseHead(1280, num_classes)
        return model
    if arch == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        model.classifier = ResidualDiseaseHead(1280, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def extract_dual_backbone_features(loader: DataLoader, split_label: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Decode images once and extract pooled 1280-d embeddings for both MobileNetV2 and EfficientNet-B0."""
    mnet = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1).eval()
    eff = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1).eval()

    mnet_feats, eff_feats, labels_list = [], [], []
    total_batches = len(loader)
    t0 = time.time()
    with torch.inference_mode():
        for bidx, (xb, yb) in enumerate(loader, 1):
            fm = nn.functional.adaptive_avg_pool2d(mnet.features(xb), (1, 1)).flatten(1)
            fe = eff.avgpool(eff.features(xb)).flatten(1)
            mnet_feats.append(fm)
            eff_feats.append(fe)
            labels_list.append(yb)
            if bidx % 25 == 0 or bidx == total_batches:
                print(f"  [{split_label}] batch {bidx}/{total_batches} ({time.time()-t0:.1f}s)", flush=True)

    y_all = torch.cat(labels_list, dim=0)
    return {
        "mobilenet_v2": (torch.cat(mnet_feats, dim=0), y_all),
        "efficientnet_b0": (torch.cat(eff_feats, dim=0), y_all),
    }


def train_head_on_features(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    class_weights: torch.Tensor,
    num_classes: int,
    epochs: int = 40,
    lr: float = 1e-3,
) -> tuple[ResidualDiseaseHead, dict]:
    head = ResidualDiseaseHead(train_x.shape[1], num_classes)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=256, shuffle=True)

    best_state = None
    best_val_f1 = -1.0
    best_val_acc = 0.0
    history = []

    val_np = val_y.numpy()
    for ep in range(1, epochs + 1):
        head.train()
        running_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = head(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(val_x)
            preds = val_logits.argmax(dim=1).numpy()
        val_acc = float(accuracy_score(val_np, preds))
        _, _, val_f1, _ = precision_recall_fscore_support(val_np, preds, average="macro", zero_division=0)
        val_f1 = float(val_f1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
        if ep in {1, 10, 20, 30, epochs}:
            history.append({"epoch": ep, "loss": round(running_loss / len(train_x), 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})

    head.load_state_dict(best_state)
    return head, {"best_val_accuracy": round(best_val_acc, 4), "best_val_macro_f1": round(best_val_f1, 4), "history": history}


def _eval_full_model(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb)
            ys.append(yb.numpy())
            ps.append(logits.argmax(dim=1).numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    acc = float(accuracy_score(y_true, y_pred))
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return float(f1), acc


def finetune_top_blocks(
    arch: str,
    head_state: dict,
    train_rows: list[dict],
    val_loader: DataLoader,
    class_to_idx: dict[str, int],
    class_weights: torch.Tensor,
    base_val_acc: float,
    base_val_f1: float,
    epochs: int = 2,
    max_per_class_per_epoch: int = 250,
) -> tuple[nn.Module, dict]:
    model = build_backbone_and_head(arch, len(class_to_idx), pretrained=True)
    model.classifier.load_state_dict(head_state)

    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.features[-2:].parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.82, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    by_cls: dict[str, list[dict]] = {}
    for r in train_rows:
        by_cls.setdefault(r["class_name"], []).append(r)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW([
        {"params": model.features[-2:].parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 3e-4},
    ], weight_decay=1e-2)

    rng = random.Random(SEED)
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_val_f1 = base_val_f1
    best_val_acc = base_val_acc
    ft_history = [{"epoch": 0, "val_acc": round(base_val_acc, 4), "val_macro_f1": round(base_val_f1, 4)}]

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        balanced_rows = []
        for _, items in sorted(by_cls.items()):
            if len(items) > max_per_class_per_epoch:
                balanced_rows.extend(rng.sample(items, max_per_class_per_epoch))
            else:
                balanced_rows.extend(items)
        rng.shuffle(balanced_rows)
        ds = ManifestImageDataset(balanced_rows, class_to_idx, train_tf)
        loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0)

        model.train()
        for block in model.features[:-2]:
            block.eval()

        running_loss = 0.0
        for bidx, (xb, yb) in enumerate(loader, 1):
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * xb.size(0)
            if bidx % 25 == 0 or bidx == len(loader):
                print(f"  [FT Ep {ep}] batch {bidx}/{len(loader)} ({time.time()-t_ep:.1f}s)", flush=True)

        val_f1, val_acc = _eval_full_model(model, val_loader)
        print(f"  [FT Ep {ep}] loss={running_loss/len(balanced_rows):.4f}, val_acc={val_acc:.4f}, val_macro_f1={val_f1:.4f}", flush=True)
        ft_history.append({"epoch": ep, "loss": round(running_loss / len(balanced_rows), 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, {"best_val_accuracy": round(best_val_acc, 4), "best_val_macro_f1": round(best_val_f1, 4), "history": ft_history}


def evaluate_from_probs(
    probs: np.ndarray,
    y_true: np.ndarray,
    idx_to_class: dict[int, str],
    class_meta: dict[str, dict],
) -> dict:
    y_pred = probs.argmax(axis=1)
    labels_idx = sorted(idx_to_class.keys())
    target_names = [idx_to_class[i] for i in labels_idx]

    overall_acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()

    per_class_raw = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=target_names, output_dict=True, zero_division=0
    )
    per_class = {
        cname: {
            "precision": round(float(per_class_raw[cname]["precision"]), 4),
            "recall": round(float(per_class_raw[cname]["recall"]), 4),
            "f1_score": round(float(per_class_raw[cname]["f1-score"]), 4),
            "support": int(per_class_raw[cname]["support"]),
        }
        for cname in target_names
        if int(per_class_raw[cname]["support"]) > 0
    }

    crop_conditioned_correct = 0
    crop_conditioned_total = 0
    per_crop_stats = {}
    for crop_name in sorted({m["crop"] for m in class_meta.values()}):
        crop_indices = [i for i in labels_idx if class_meta[idx_to_class[i]]["crop"] == crop_name]
        mask = np.isin(y_true, crop_indices)
        if not np.any(mask):
            continue
        sub_probs = probs[mask][:, crop_indices]
        sub_true = y_true[mask]
        sub_pred = np.array([crop_indices[j] for j in sub_probs.argmax(axis=1)])
        sub_conf = sub_probs.max(axis=1) / np.maximum(sub_probs.sum(axis=1), 1e-8)

        c_acc = float(accuracy_score(sub_true, sub_pred))
        accepted = sub_conf >= DEFAULT_DISEASE_CONFIDENCE_THRESHOLD
        acc_on_accepted = float(accuracy_score(sub_true[accepted], sub_pred[accepted])) if np.any(accepted) else None
        per_crop_stats[crop_name] = {
            "samples": int(np.sum(mask)),
            "crop_conditioned_accuracy": round(c_acc, 4),
            "accepted_fraction_at_threshold": round(float(np.mean(accepted)), 4),
            "accepted_accuracy": round(acc_on_accepted, 4) if acc_on_accepted is not None else None,
        }
        crop_conditioned_correct += int(np.sum(sub_true == sub_pred))
        crop_conditioned_total += int(np.sum(mask))

    return {
        "total_samples": int(len(y_true)),
        "global_17class_accuracy": round(overall_acc, 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "weighted_precision": round(float(wp), 4),
        "weighted_recall": round(float(wr), 4),
        "weighted_f1": round(float(wf1), 4),
        "crop_conditioned_accuracy": round(crop_conditioned_correct / max(1, crop_conditioned_total), 4),
        "per_crop_conditioned": per_crop_stats,
        "per_class": per_class,
        "confusion_matrix_labels": target_names,
        "confusion_matrix": cm,
    }


def main() -> None:
    set_seed(SEED)
    t_start = time.time()

    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    pv_rows = manifest["plantvillage_splits"]
    pd_rows = manifest["plantdoc_field_eval"]

    train_rows = [r for r in pv_rows if r["split"] == "train"]
    val_rows = [r for r in pv_rows if r["split"] == "val"]
    test_rows = [r for r in pv_rows if r["split"] == "test"]

    class_names = sorted({r["class_name"] for r in pv_rows})
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    class_meta = {}
    for r in pv_rows:
        class_meta[r["class_name"]] = {"crop": r["crop"], "disease": r["disease"], "is_healthy": r["is_healthy"]}

    train_counts = Counter(class_to_idx[r["class_name"]] for r in train_rows)
    total_train = len(train_rows)
    weights_np = np.array(
        [(total_train / (len(class_names) * train_counts[i])) ** 0.5 for i in range(len(class_names))],
        dtype=np.float32,
    )
    weights_np = weights_np / weights_np.mean()
    class_weights = torch.tensor(weights_np, dtype=torch.float32)

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_loader = DataLoader(ManifestImageDataset(train_rows, class_to_idx, eval_tf), batch_size=128, shuffle=False, num_workers=0)
    val_loader = DataLoader(ManifestImageDataset(val_rows, class_to_idx, eval_tf), batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(ManifestImageDataset(test_rows, class_to_idx, eval_tf), batch_size=128, shuffle=False, num_workers=0)
    pd_loader = DataLoader(ManifestImageDataset(pd_rows, class_to_idx, eval_tf), batch_size=128, shuffle=False, num_workers=0)

    print("=== Extracting single-pass dual backbone features (MobileNetV2 + EfficientNet-B0) ===", flush=True)
    train_feats = extract_dual_backbone_features(train_loader, "train(16900)")
    val_feats = extract_dual_backbone_features(val_loader, "val(3623)")

    comparison = {}
    best_arch = None
    best_head = None
    best_head_res = None
    best_head_score = -1.0

    for arch in ["mobilenet_v2", "efficientnet_b0"]:
        tx, ty = train_feats[arch]
        vx, vy = val_feats[arch]
        head, res = train_head_on_features(tx, ty, vx, vy, class_weights, len(class_names), epochs=40, lr=1e-3)
        comparison[arch] = res
        print(f"[{arch} head-only] val_acc={res['best_val_accuracy']}, val_macro_f1={res['best_val_macro_f1']}", flush=True)
        if res["best_val_macro_f1"] > best_head_score:
            best_head_score = res["best_val_macro_f1"]
            best_arch = arch
            best_head = head
            best_head_res = res

    print(f"\n=== Fine-tuning top 2 blocks of winning architecture: {best_arch} ===", flush=True)
    ft_t0 = time.time()
    final_model, ft_res = finetune_top_blocks(
        arch=best_arch,
        head_state=best_head.state_dict(),
        train_rows=train_rows,
        val_loader=val_loader,
        class_to_idx=class_to_idx,
        class_weights=class_weights,
        base_val_acc=best_head_res["best_val_accuracy"],
        base_val_f1=best_head_res["best_val_macro_f1"],
        epochs=2,
        max_per_class_per_epoch=250,
    )
    ft_res["elapsed_seconds"] = round(time.time() - ft_t0, 2)

    print("\n=== Evaluating final model on held-out PlantVillage TEST split (3,620 images) ===", flush=True)
    final_model.eval()
    test_probs_l, test_y_l = [], []
    with torch.inference_mode():
        for xb, yb in test_loader:
            test_probs_l.append(torch.softmax(final_model(xb), dim=1).numpy())
            test_y_l.append(yb.numpy())
    test_eval = evaluate_from_probs(np.concatenate(test_probs_l), np.concatenate(test_y_l), idx_to_class, class_meta)
    print(f"[PlantVillage TEST] global_acc={test_eval['global_17class_accuracy']}, macro_f1={test_eval['macro_f1']}, crop_conditioned_acc={test_eval['crop_conditioned_accuracy']}", flush=True)

    print("\n=== Evaluating final model on out-of-distribution PlantDoc FIELD split (1,347 images) ===", flush=True)
    pd_probs_l, pd_y_l = [], []
    with torch.inference_mode():
        for xb, yb in pd_loader:
            pd_probs_l.append(torch.softmax(final_model(xb), dim=1).numpy())
            pd_y_l.append(yb.numpy())
    plantdoc_eval = evaluate_from_probs(np.concatenate(pd_probs_l), np.concatenate(pd_y_l), idx_to_class, class_meta)
    print(f"[PlantDoc FIELD] global_acc={plantdoc_eval['global_17class_accuracy']}, macro_f1={plantdoc_eval['macro_f1']}, crop_conditioned_acc={plantdoc_eval['crop_conditioned_accuracy']}", flush=True)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": best_arch,
            "num_classes": len(class_names),
            "class_names": class_names,
            "class_meta": class_meta,
            "input_size": 224,
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
            "model_version": "plantvillage_v1",
            "model_state_dict": {k: v.cpu() for k, v in final_model.state_dict().items()},
        },
        CHECKPOINT_PATH,
    )

    metadata = {
        "model_version": "plantvillage_v1",
        "architecture": best_arch,
        "dataset": {
            "name": "PlantVillage (spMohanty/PlantVillage-Dataset, raw/color subset)",
            "license": "CC BY-SA 3.0",
            "field_benchmark": "PlantDoc (pratikkayal/PlantDoc-Dataset, CC BY 4.0)",
            "train_images": len(train_rows),
            "val_images": len(val_rows),
            "test_images": len(test_rows),
        },
        "supported_crops": sorted({m["crop"] for m in class_meta.values()}),
        "default_confidence_threshold": DEFAULT_DISEASE_CONFIDENCE_THRESHOLD,
        "default_min_margin": DEFAULT_DISEASE_MIN_MARGIN,
        "input_size": 224,
        "classes": [
            {
                "index": i,
                "class_key": cname,
                "crop": class_meta[cname]["crop"],
                "disease_name": class_meta[cname]["disease"],
                "is_healthy": class_meta[cname]["is_healthy"],
            }
            for i, cname in enumerate(class_names)
        ],
        "held_out_test_summary": {
            "global_17class_accuracy": test_eval["global_17class_accuracy"],
            "macro_f1": test_eval["macro_f1"],
            "crop_conditioned_accuracy": test_eval["crop_conditioned_accuracy"],
        },
        "plantdoc_field_summary": {
            "global_17class_accuracy": plantdoc_eval["global_17class_accuracy"],
            "macro_f1": plantdoc_eval["macro_f1"],
            "crop_conditioned_accuracy": plantdoc_eval["crop_conditioned_accuracy"],
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_report = {
        "seed": SEED,
        "total_training_wall_seconds": round(time.time() - t_start, 2),
        "architecture_comparison_val": comparison,
        "selected_architecture": best_arch,
        "top_block_finetuning_val": ft_res,
        "plantvillage_held_out_test": test_eval,
        "plantdoc_out_of_domain_field_eval": plantdoc_eval,
    }
    EVAL_REPORT_PATH.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoint -> {CHECKPOINT_PATH}\nSaved metadata -> {METADATA_PATH}\nSaved eval report -> {EVAL_REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
