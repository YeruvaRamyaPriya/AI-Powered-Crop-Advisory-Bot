
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import gc
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Optional

from PIL import Image, ImageOps

from app.runtime_config import is_low_memory_mode
from app.schemas.disease_schema import DiseaseCandidate, DiseaseModelInfo

logger = logging.getLogger(__name__)

DEFAULT_DISEASE_WEIGHTS_DIR = Path(__file__).resolve().parent / "disease_weights"
_PHASE5_CAL_CKPT = DEFAULT_DISEASE_WEIGHTS_DIR / "phase5_calibrated_classifier.pt"
_PHASE5_CAL_META = DEFAULT_DISEASE_WEIGHTS_DIR / "phase5_calibrated_metadata.json"
_PHASE5_DEFAULT_CKPT = DEFAULT_DISEASE_WEIGHTS_DIR / "phase5_multicrop_classifier.pt"
_PHASE5_DEFAULT_META = DEFAULT_DISEASE_WEIGHTS_DIR / "phase5_multicrop_metadata.json"
_PHASE4_DEFAULT_CKPT = DEFAULT_DISEASE_WEIGHTS_DIR / "disease_classifier.pt"
_PHASE4_DEFAULT_META = DEFAULT_DISEASE_WEIGHTS_DIR / "disease_metadata.json"
_BIOCLIP_CATALOG_PATH = Path(__file__).resolve().parent / "crop_catalog.json"


def _resolve_default_weights_paths() -> tuple[Path, Path]:
    ckpt_env = os.getenv("DISEASE_CHECKPOINT_PATH")
    meta_env = os.getenv("DISEASE_METADATA_PATH")

    if ckpt_env:
        return Path(ckpt_env), Path(meta_env) if meta_env else _PHASE5_CAL_META

    if _PHASE5_CAL_CKPT.exists():
        return _PHASE5_CAL_CKPT, Path(meta_env) if meta_env else _PHASE5_CAL_META

    if _PHASE5_DEFAULT_CKPT.exists():
        return _PHASE5_DEFAULT_CKPT, Path(meta_env) if meta_env else _PHASE5_DEFAULT_META

    return _PHASE4_DEFAULT_CKPT, Path(meta_env) if meta_env else _PHASE4_DEFAULT_META


def _load_bioclip_crop_names() -> list[str]:
    if not _BIOCLIP_CATALOG_PATH.exists():
        return []

    try:
        items = json.loads(_BIOCLIP_CATALOG_PATH.read_text(encoding="utf-8"))
        return sorted(str(item["plant_name"]) for item in items if "plant_name" in item)
    except Exception:
        return []


DEFAULT_DISEASE_CHECKPOINT_PATH, DEFAULT_DISEASE_METADATA_PATH = _resolve_default_weights_paths()

_HEAD_CLS_LOCK = threading.Lock()
_RESIDUAL_HEAD_CLS: Any = None


def _get_residual_disease_head_cls() -> Any:
    """Lazily define ResidualDiseaseHead so importing this module does not import PyTorch."""
    global _RESIDUAL_HEAD_CLS

    if _RESIDUAL_HEAD_CLS is not None:
        return _RESIDUAL_HEAD_CLS

    with _HEAD_CLS_LOCK:
        if _RESIDUAL_HEAD_CLS is None:
            import torch
            import torch.nn as nn

            class ResidualDiseaseHead(nn.Module):
                """Two-layer regularized classification head."""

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

            _RESIDUAL_HEAD_CLS = ResidualDiseaseHead

    return _RESIDUAL_HEAD_CLS


def __getattr__(name: str) -> Any:
    if name == "ResidualDiseaseHead":
        return _get_residual_disease_head_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class UnsupportedCropForDiseaseError(Exception):
    """Raised when the verified plant species has no trained disease detection head."""

    def __init__(self, crop_name: str, supported_crops: list[str]) -> None:
        super().__init__(
            f"Crop '{crop_name}' is not supported by the disease detection model. "
            f"Supported crops: {', '.join(supported_crops) or 'none'}."
        )
        self.crop_name = crop_name
        self.supported_crops = supported_crops


class DiseaseModelNotReadyError(Exception):
    """Raised when disease inference is requested while disease weights are unloaded."""

    def __init__(
        self,
        message: str,
        model_info: DiseaseModelInfo,
        image_metadata=None,
        plant_identification=None,
        identified_crop: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.model_info = model_info
        self.image_metadata = image_metadata
        self.plant_identification = plant_identification
        self.identified_crop = identified_crop


@dataclass
class DiseaseClassificationOutput:
    crop: str
    candidates: list[DiseaseCandidate]
    top1_confidence: float
    top2_confidence: Optional[float]
    probability_margin: Optional[float]
    calibration_temperature: float = 1.0
    ood_similarity: Optional[float] = None
    ood_threshold: Optional[float] = None
    logit_energy: Optional[float] = None
    ood_energy_threshold: Optional[float] = None
    is_out_of_distribution: bool = False
    crop_support_tier: str = "supported"


class BaseDiseaseClassifier(ABC):
    """Abstract interface for crop-conditioned plant disease and pest classifiers."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

    @property
    @abstractmethod
    def supported_crops(self) -> list[str]:
        ...

    @abstractmethod
    def load(self) -> bool:
        ...

    @abstractmethod
    def get_model_info(self) -> DiseaseModelInfo:
        ...

    @abstractmethod
    def get_classes_by_crop(self) -> dict[str, list[dict]]:
        ...

    @abstractmethod
    def predict_for_crop(
        self,
        image: Image.Image,
        crop_name: str,
        top_k: int = 3,
    ) -> DiseaseClassificationOutput:
        ...


class TorchvisionDiseaseClassifier(BaseDiseaseClassifier):
    """
    Crop-conditioned disease classifier backed by a locally saved PyTorch checkpoint.
    Supports MobileNetV2 and EfficientNet-B0 architectures.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
    ) -> None:
        default_ckpt, default_meta = _resolve_default_weights_paths()

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else default_ckpt
        self.metadata_path = Path(metadata_path) if metadata_path is not None else default_meta

        self._lock = threading.Lock()
        self._torch: Any = None
        self._loaded = False
        self._load_error: Optional[str] = None
        self._model: Any = None
        self._backbone_features: Any = None
        self._backbone_pool: Any = None
        self._shared_head: Any = None
        self._crop_heads: dict[str, Any] = {}
        self._head_type: str = "shared"
        self._architecture: str = "uninitialized"
        self._model_version: str = "uninitialized"
        self._class_names: list[str] = []
        self._class_meta: dict[str, dict] = {}
        self._crop_to_indices: dict[str, list[int]] = {}
        self._crop_canonical_map: dict[str, str] = {}
        self._temperature_by_crop: dict[str, float] = {}
        self._ood_centroids: dict[str, Any] = {}
        self._ood_thresholds: dict[str, float] = {}
        self._ood_energy_thresholds: dict[str, float] = {}
        self._crop_support_tiers: dict[str, str] = {}
        self._bioclip_crops: list[str] = _load_bioclip_crop_names()
        self._dataset_source: Optional[str] = None
        self._dataset_license: Optional[str] = None
        self._transform: Any = None

    @property
    def is_loaded(self) -> bool:
        if not self._loaded or self._torch is None or self._backbone_pool is None or self._transform is None:
            return False

        if self._head_type == "hierarchical":
            return self._backbone_features is not None and bool(self._crop_heads)

        return self._model is not None or (
            self._backbone_features is not None and self._shared_head is not None
        )

    @property
    def trained_crops(self) -> list[str]:
        return sorted(self._crop_canonical_map.values())

    @property
    def supported_crops(self) -> list[str]:
        if not self._crop_support_tiers:
            return self.trained_crops

        return sorted(
            c for c in self.trained_crops
            if self._crop_support_tiers.get(c, "supported") == "supported"
        )

    @property
    def experimental_crops(self) -> list[str]:
        if not self._crop_support_tiers:
            return []

        return sorted(
            c for c in self.trained_crops
            if self._crop_support_tiers.get(c) == "experimental"
        )

    def _build_backbone(self, arch: str) -> Any:
        import torchvision.models as tv_models

        if arch == "mobilenet_v2":
            return tv_models.mobilenet_v2(weights=None).features

        if arch == "efficientnet_b0":
            return tv_models.efficientnet_b0(weights=None).features

        raise ValueError(f"Unsupported saved architecture '{arch}'")

    def _build_model_skeleton(self, arch: str, num_classes: int) -> Any:
        import torchvision.models as tv_models

        head_cls = _get_residual_disease_head_cls()

        if arch == "mobilenet_v2":
            net = tv_models.mobilenet_v2(weights=None)
            net.classifier = head_cls(1280, num_classes)
            return net

        if arch == "efficientnet_b0":
            net = tv_models.efficientnet_b0(weights=None)
            net.classifier = head_cls(1280, num_classes)
            return net

        raise ValueError(f"Unsupported saved architecture '{arch}'")

    def load(self) -> bool:
        if self.is_loaded:
            return True

        with self._lock:
            if self.is_loaded:
                return True

            if is_low_memory_mode():
                self._load_error = (
                    "Disease classification model (EfficientNet-B0) is temporarily disabled in "
                    "low-memory mode (LOW_MEMORY_MODE=true) to keep the server stable within 512 MB RAM."
                )
                self._loaded = False
                return False

            ckpt = None

            try:
                if not self.checkpoint_path.exists():
                    raise FileNotFoundError(
                        f"Disease model checkpoint not found at '{self.checkpoint_path.name}'."
                    )

                import torch
                import torch.nn as nn
                from torchvision import transforms

                # Limit CPU threading on small hosting instances.
                torch.set_num_threads(1)

                head_cls = _get_residual_disease_head_cls()

                # mmap can reduce checkpoint loading memory when supported.
                try:
                    ckpt = torch.load(
                        self.checkpoint_path,
                        map_location="cpu",
                        weights_only=True,
                        mmap=True,
                    )
                except (TypeError, RuntimeError):
                    ckpt = torch.load(
                        self.checkpoint_path,
                        map_location="cpu",
                        weights_only=True,
                    )

                arch = ckpt["architecture"]
                head_type = str(ckpt.get("head_type", "shared"))
                class_names = list(ckpt["class_names"])
                class_meta = dict(ckpt["class_meta"])
                num_classes = int(ckpt.get("num_classes", len(class_names)))

                mean = ckpt.get("imagenet_mean", [0.485, 0.456, 0.406])
                std = ckpt.get("imagenet_std", [0.229, 0.224, 0.225])
                input_size = int(ckpt.get("input_size", 224))

                crop_to_indices: dict[str, list[int]] = {}
                crop_canonical_map: dict[str, str] = {}

                for idx, cname in enumerate(class_names):
                    crop = str(class_meta[cname]["crop"]).strip()
                    crop_canonical_map[crop.lower()] = crop
                    crop_to_indices.setdefault(crop, []).append(idx)

                self._model = None
                self._backbone_features = None
                self._shared_head = None
                self._crop_heads = {}

                if head_type == "hierarchical":
                    backbone = self._build_backbone(arch)
                    backbone.load_state_dict(
                        ckpt["backbone_state_dict"],
                        strict=True,
                    )
                    backbone.eval()

                    crop_heads: dict[str, Any] = {}
                    raw_heads = ckpt["crop_heads_state_dict"]

                    for crop, c_idxs in crop_to_indices.items():
                        chead = head_cls(1280, len(c_idxs))
                        chead.load_state_dict(raw_heads[crop], strict=True)
                        chead.eval()
                        crop_heads[crop] = chead

                    self._backbone_features = backbone
                    self._crop_heads = crop_heads

                elif "backbone_state_dict" in ckpt and "shared_head_state_dict" in ckpt:
                    backbone = self._build_backbone(arch)
                    backbone.load_state_dict(
                        ckpt["backbone_state_dict"],
                        strict=True,
                    )
                    backbone.eval()

                    shead = head_cls(1280, num_classes)
                    shead.load_state_dict(
                        ckpt["shared_head_state_dict"],
                        strict=True,
                    )
                    shead.eval()

                    self._backbone_features = backbone
                    self._shared_head = shead

                else:
                    model = self._build_model_skeleton(arch, num_classes)
                    model.load_state_dict(ckpt["model_state_dict"], strict=True)
                    model.eval()

                    self._model = model
                    self._backbone_features = model.features
                    self._shared_head = model.classifier

                ds_source, ds_license = None, None

                if self.metadata_path.exists():
                    try:
                        meta_doc = json.loads(
                            self.metadata_path.read_text(encoding="utf-8")
                        )
                        ds_source = meta_doc.get("dataset", {}).get("name")
                        ds_license = meta_doc.get("dataset", {}).get("license")
                    except Exception:
                        logger.warning("Could not read disease metadata file.")

                self._torch = torch
                self._backbone_pool = nn.AdaptiveAvgPool2d((1, 1))
                self._head_type = head_type
                self._architecture = arch
                self._model_version = str(
                    ckpt.get("model_version", "plantvillage_v1")
                )

                self._class_names = class_names
                self._class_meta = class_meta
                self._crop_to_indices = crop_to_indices
                self._crop_canonical_map = crop_canonical_map

                self._temperature_by_crop = {
                    str(k): float(v)
                    for k, v in ckpt.get("temperature_by_crop", {}).items()
                }

                self._ood_centroids = {
                    str(k): v.float()
                    for k, v in ckpt.get("ood_centroids", {}).items()
                }

                self._ood_thresholds = {
                    str(k): float(v)
                    for k, v in ckpt.get("ood_thresholds", {}).items()
                }

                self._ood_energy_thresholds = {
                    str(k): float(v)
                    for k, v in ckpt.get("ood_energy_thresholds", {}).items()
                }

                self._crop_support_tiers = {
                    str(k): str(v)
                    for k, v in ckpt.get("crop_support_tiers", {}).items()
                }

                self._dataset_source = ds_source
                self._dataset_license = ds_license

                self._transform = transforms.Compose([
                    transforms.Resize(int(round(input_size * 256 / 224))),
                    transforms.CenterCrop(input_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])

                # Release checkpoint state dictionaries after model construction.
                del ckpt
                ckpt = None
                gc.collect()

                self._load_error = None
                self._loaded = True

                logger.info(
                    "Disease classifier loaded (%s, head=%s, %d classes across %d crops).",
                    arch,
                    head_type,
                    num_classes,
                    len(crop_to_indices),
                )

                return True

            except Exception as exc:
                ckpt = None
                gc.collect()

                self._torch = None
                self._model = None
                self._backbone_features = None
                self._backbone_pool = None
                self._shared_head = None
                self._crop_heads = {}
                self._transform = None
                self._loaded = False

                self._load_error = (
                    f"Failed to load disease classifier weights: "
                    f"{type(exc).__name__}: {exc}"
                )

                logger.warning(self._load_error)
                return False

    def get_model_info(self) -> DiseaseModelInfo:
        cal_method = None

        if self._temperature_by_crop:
            has_softening = any(
                t > 1.0001 for t in self._temperature_by_crop.values()
            )

            cal_method = (
                "constrained_per_crop_temperature_scaling "
                "(T>=1.0; preserved T=1.0 with label-smoothing=0.04)"
                if not has_softening
                else "constrained_per_crop_temperature_scaling (T>=1.0)"
            )

        ood_method = None

        if self._ood_energy_thresholds and self._ood_thresholds:
            ood_method = "domain_robust_hybrid (logit_energy_p02 + cosine_floor_0.30)"
        elif self._ood_thresholds:
            ood_method = "cosine_centroid_p01"

        trained_set = set(self.trained_crops)
        unsupported = sorted(
            c for c in self._bioclip_crops if c not in trained_set
        )

        registry = {}

        for c in self.supported_crops:
            registry[c] = "supported"

        for c in self.experimental_crops:
            registry[c] = "experimental"

        for c in unsupported:
            registry[c] = "unsupported"

        return DiseaseModelInfo(
            is_model_loaded=self.is_loaded,
            model_version=self._model_version,
            architecture=self._architecture,
            head_type=self._head_type,
            calibration_method=cal_method,
            ood_method=ood_method,
            device="cpu",
            supported_crops=self.supported_crops,
            experimental_crops=self.experimental_crops,
            unsupported_crops=unsupported,
            crop_support_registry=registry,
            class_count=len(self._class_names),
            dataset_source=self._dataset_source,
            dataset_license=self._dataset_license,
            load_error=self._load_error,
        )

    def get_classes_by_crop(self) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {}

        for cname in self._class_names:
            meta = self._class_meta[cname]
            crop = meta["crop"]

            grouped.setdefault(crop, []).append({
                "class_key": cname,
                "disease_name": meta["disease"],
                "is_healthy": bool(meta["is_healthy"]),
                "category_type": meta.get("category_type", "disease"),
                "support_status": self._crop_support_tiers.get(crop, "supported"),
            })

        return grouped

    def resolve_supported_crop(self, crop_name: str) -> Optional[str]:
        return self._crop_canonical_map.get((crop_name or "").strip().lower())

    def predict_for_crop(
        self,
        image: Image.Image,
        crop_name: str,
        top_k: int = 3,
    ) -> DiseaseClassificationOutput:
        if not self.is_loaded:
            raise DiseaseModelNotReadyError(
                message=self._load_error or "Disease detection model is not loaded.",
                model_info=self.get_model_info(),
            )

        canonical_crop = self.resolve_supported_crop(crop_name)

        if canonical_crop is None:
            raise UnsupportedCropForDiseaseError(crop_name, self.trained_crops)

        crop_indices = self._crop_to_indices[canonical_crop]

        rgb = ImageOps.exif_transpose(image).convert("RGB")
        tensor = self._transform(rgb).unsqueeze(0)

        temperature = float(
            self._temperature_by_crop.get(canonical_crop, 1.0)
        )

        ood_sim: Optional[float] = None
        ood_thr: Optional[float] = self._ood_thresholds.get(canonical_crop)
        logit_energy: Optional[float] = None
        energy_thr: Optional[float] = self._ood_energy_thresholds.get(canonical_crop)
        is_ood = False

        torch = self._torch

        with torch.inference_mode():
            feat = self._backbone_pool(
                self._backbone_features(tensor)
            ).flatten(1)

            if self._head_type == "hierarchical":
                crop_logits = self._crop_heads[canonical_crop](feat).squeeze(0)
            else:
                logits = self._shared_head(feat).squeeze(0)
                crop_logits = logits[crop_indices]

            raw_probs = torch.softmax(crop_logits, dim=0).cpu().tolist()

            cal_probs = torch.softmax(
                crop_logits / max(1e-3, temperature),
                dim=0,
            ).cpu().tolist()

            logit_energy = round(
                float(torch.logsumexp(crop_logits, dim=0).item()),
                4,
            )

            cos_ood = False

            if canonical_crop in self._ood_centroids and ood_thr is not None:
                z = torch.nn.functional.normalize(feat, dim=1)
                centroids = self._ood_centroids[canonical_crop]

                ood_sim = round(
                    float((z @ centroids.T).max().item()),
                    4,
                )

                cos_ood = ood_sim < ood_thr

            energy_ood = (
                energy_thr is not None
                and logit_energy < energy_thr
            )

            is_ood = cos_ood or energy_ood

        paired = sorted(
            zip(crop_indices, cal_probs, raw_probs),
            key=lambda item: item[1],
            reverse=True,
        )

        candidates: list[DiseaseCandidate] = []

        for idx, cal_p, raw_p in paired[:max(1, top_k)]:
            cname = self._class_names[idx]
            cmeta = self._class_meta[cname]

            candidates.append(
                DiseaseCandidate(
                    class_key=cname,
                    crop=canonical_crop,
                    disease_name=cmeta["disease"],
                    is_healthy=bool(cmeta["is_healthy"]),
                    category_type=cmeta.get("category_type", "disease"),
                    raw_confidence=round(float(raw_p), 4),
                    confidence=round(float(cal_p), 4),
                )
            )

        top1_conf = float(paired[0][1])
        top2_conf = float(paired[1][1]) if len(paired) > 1 else None

        margin = (
            round(top1_conf - top2_conf, 4)
            if top2_conf is not None
            else None
        )

        return DiseaseClassificationOutput(
            crop=canonical_crop,
            candidates=candidates,
            top1_confidence=round(top1_conf, 4),
            top2_confidence=round(top2_conf, 4) if top2_conf is not None else None,
            probability_margin=margin,
            calibration_temperature=round(temperature, 4),
            ood_similarity=ood_sim,
            ood_threshold=round(float(ood_thr), 4) if ood_thr is not None else None,
            logit_energy=logit_energy,
            ood_energy_threshold=round(float(energy_thr), 4) if energy_thr is not None else None,
            is_out_of_distribution=is_ood,
            crop_support_tier=self._crop_support_tiers.get(
                canonical_crop,
                "supported",
            ),
        )
