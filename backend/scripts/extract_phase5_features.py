import json
from pathlib import Path
import time

from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models
from torchvision import transforms

BACKEND_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = BACKEND_DIR / "dataset" / "multicrop_splits" / "split_manifest.json"
CACHE_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\eb0a7c14-5e6e-4a97-9306-ee6369b9f7f9\scratch\phase5_feature_cache"
)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEED = 42


class SplitDataset(Dataset):
    def __init__(self, rows: list[dict], class_to_idx: dict[str, int], transform) -> None:
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        p = BACKEND_DIR / row["rel_path"]
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = self.transform(im)
        key = row.get("class_key") or row["canonical_class"]
        return x, self.class_to_idx[key]


def extract_dual(rows: list[dict], class_to_idx: dict[str, int], transform, label: str, mnet, eff):
    loader = DataLoader(SplitDataset(rows, class_to_idx, transform), batch_size=128, shuffle=False, num_workers=0)
    fm_list, fe_list, y_list = [], [], []
    t0 = time.time()
    n_batches = len(loader)
    with torch.inference_mode():
        for bidx, (xb, yb) in enumerate(loader, 1):
            fm = nn.functional.adaptive_avg_pool2d(mnet.features(xb), (1, 1)).flatten(1)
            fe = eff.avgpool(eff.features(xb)).flatten(1)
            fm_list.append(fm.half())
            fe_list.append(fe.half())
            y_list.append(yb)
            if bidx % 40 == 0 or bidx == n_batches:
                print(f"  [{label}] batch {bidx}/{n_batches} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "mobilenet_v2": torch.cat(fm_list, dim=0),
        "efficientnet_b0": torch.cat(fe_list, dim=0),
        "labels": torch.cat(y_list, dim=0),
    }


def main() -> None:
    torch.manual_seed(SEED)
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_rows = data["multicrop_splits"]
    pd_rows = data["plantdoc_field_eval"]

    class_names = sorted({r["class_key"] for r in all_rows})
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    pd_filtered = [r for r in pd_rows if r["canonical_class"] in class_to_idx]

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    field_aug_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0), ratio=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.20),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    mnet = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1).eval()
    eff = tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1).eval()

    meta_out = {
        "class_names": class_names,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_count": len(test_rows),
        "plantdoc_count": len(pd_filtered),
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    tasks = [
        ("val", val_rows, eval_tf),
        ("test", test_rows, eval_tf),
        ("plantdoc", pd_filtered, eval_tf),
        ("train_clean", train_rows, eval_tf),
        ("train_field_aug", train_rows, field_aug_tf),
    ]
    for name, rows, tf in tasks:
        out_pt = CACHE_DIR / f"{name}.pt"
        if out_pt.exists():
            print(f"[{name}] already cached -> skipping", flush=True)
            continue
        print(f"\nExtracting [{name}] ({len(rows)} images)...", flush=True)
        res = extract_dual(rows, class_to_idx, tf, name, mnet, eff)
        torch.save(res, out_pt)
        print(f"Saved {out_pt.name}", flush=True)


if __name__ == "__main__":
    main()
