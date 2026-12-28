"""
Lightweight ONNX Runtime CPU Crop-Conditioned Disease Classifier (MobileNetV3-Small INT8).

ZERO PyTorch, torchvision, or open_clip imports — engineered specifically for
low-memory deployments such as Render Free (512 MB RAM).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Optional

import numpy as np
from PIL import Image

from app.ai_models.lightweight_plant_classifier import (
    CATALOG_PATH,
    DEFAULT_METADATA_PATH,
    LIGHTWEIGHT_DIR,
    _softmax,
    preprocess_pil_for_mobilenet,
)
from app.schemas.disease_schema import DiseaseCandidate, DiseaseModelInfo

logger = logging.getLogger(__name__)

DEFAULT_DISEASE_ONNX_PATH = Path(
    os.getenv("LIGHTWEIGHT_DISEASE_ONNX_PATH", str(LIGHTWEIGHT_DIR / "disease_mobilenet_v3_small.int8.onnx"))
)


class LightweightUnsupportedCropError(Exception):
    def __init__(self, crop_name: str, supported_crops: list[str]) -> None:
        super().__init__(
            f"Crop '{crop_name}' is not supported by the lightweight disease detection model. "
            f"Supported crops: {', '.join(supported_crops) or 'none'}."
        )
        self.crop_name = crop_name
        self.supported_crops = supported_crops


@dataclass
class LightweightDiseaseOutput:
    crop: str
    candidates: list[DiseaseCandidate]
    top1_confidence: float
    top2_confidence: Optional[float]
    probability_margin: Optional[float]
    calibration_temperature: float
    ood_similarity: Optional[float]
    ood_threshold: Optional[float]
    is_out_of_distribution: bool
    crop_support_tier: str = "supported"
    logit_energy: Optional[float] = None
    ood_energy_threshold: Optional[float] = None


def _load_catalog_crop_names() -> list[str]:
    if not CATALOG_PATH.exists():
        return []
    try:
        items = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        return sorted(str(it["plant_name"]) for it in items if "plant_name" in it)
    except Exception:
        return []


class LightweightONNXDiseaseClassifier:
    """Lazy, thread-safe ONNX Runtime CPU MobileNetV3-Small hierarchical disease classifier."""

    is_lightweight = True

    def __init__(
        self,
        onnx_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path) if onnx_path else DEFAULT_DISEASE_ONNX_PATH
        self.metadata_path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
        self._session: Any = None
        self._input_name: str = "image"
        self._lock = threading.Lock()
        self._meta: dict[str, Any] = {}
        self._crops: list[str] = []
        self._crop_slices: dict[str, tuple[int, int]] = {}
        self._classes: list[dict[str, Any]] = []
        self._temps: dict[str, float] = {}
        self._centroids: dict[str, np.ndarray] = {}
        self._ood_thresholds: dict[str, float] = {}
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def supported_crops(self) -> list[str]:
        return list(self._crops)

    @property
    def experimental_crops(self) -> list[str]:
        return []

    @property
    def trained_crops(self) -> list[str]:
        return list(self._crops)

    def resolve_supported_crop(self, crop_name: str) -> Optional[str]:
        target = (crop_name or "").strip().lower()
        for c in self._crops:
            if c.lower() == target:
                return c
        return None

    def load(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            try:
                if not self.onnx_path.exists():
                    self._load_error = f"Lightweight disease ONNX model file not found: {self.onnx_path.name}"
                    return False
                if not self.metadata_path.exists():
                    self._load_error = f"Lightweight model metadata file not found: {self.metadata_path.name}"
                    return False

                import onnxruntime as ort

                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                crops = list(meta.get("supported_crops", []))
                slices = {str(k): (int(v[0]), int(v[1])) for k, v in (meta.get("crop_slices") or {}).items()}
                classes = list(meta.get("classes", []))
                temps = {str(k): float(v) for k, v in (meta.get("disease_temperature_by_crop") or {}).items()}
                centroids: dict[str, np.ndarray] = {}
                for k, v in (meta.get("disease_ood_centroids") or {}).items():
                    arr = np.asarray(v, dtype=np.float32)
                    centroids[str(k)] = arr / (np.linalg.norm(arr) + 1e-12)
                ood_thr = {str(k): float(v) for k, v in (meta.get("disease_ood_thresholds_by_crop") or {}).items()}

                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.enable_mem_pattern = False
                so.enable_cpu_mem_arena = False
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

                sess = ort.InferenceSession(
                    str(self.onnx_path),
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = sess.get_inputs()[0].name
                self._meta = meta
                self._crops = crops
                self._crop_slices = slices
                self._classes = classes
                self._temps = temps
                self._centroids = centroids
                self._ood_thresholds = ood_thr
                self._session = sess
                self._load_error = None
                logger.info(
                    "Loaded lightweight ONNX disease classifier (%s, %d crops, %d classes).",
                    self.onnx_path.name,
                    len(crops),
                    len(classes),
                )
                return True
            except Exception as exc:
                self._load_error = f"Failed to load lightweight disease ONNX model ({type(exc).__name__})."
                logger.exception("Lightweight disease ONNX load failure: %s", type(exc).__name__)
                return False

    def unload(self) -> None:
        with self._lock:
            self._session = None

    def get_classes_by_crop(self) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = {c: [] for c in self._crops}
        for cls in self._classes:
            crop = str(cls.get("crop", ""))
            if crop in grouped:
                grouped[crop].append({
                    "class_key": cls["class_key"],
                    "disease_name": cls["disease_name"],
                    "is_healthy": bool(cls.get("is_healthy", False)),
                })
        return grouped

    def get_model_info(self) -> DiseaseModelInfo:
        catalog = _load_catalog_crop_names()
        supported_set = {c.lower() for c in self._crops}
        unsupported = [c for c in catalog if c.lower() not in supported_set]
        registry: dict[str, str] = {}
        for c in self._crops:
            registry[c] = "supported"
        for c in unsupported:
            registry[c] = "unsupported"
        return DiseaseModelInfo(
            is_model_loaded=self.is_loaded,
            model_version=str(self._meta.get("model_version") or "lightweight_mobilenet_v3_small_v1"),
            architecture="mobilenet_v3_small_onnx_int8",
            head_type="hierarchical",
            calibration_method="per_crop_temperature_scaling_T>=1.0",
            ood_method="cosine_centroid_val_p02",
            device="cpu (onnxruntime)",
            supported_crops=list(self._crops),
            experimental_crops=[],
            unsupported_crops=unsupported,
            crop_support_registry=registry,
            class_count=len(self._classes),
            dataset_source="PlantVillage (17 cls) + 16 Project-AgML/Inria HF datasets",
            dataset_license="CC BY 4.0 / CC BY-SA 3.0",
            load_error=self._load_error,
        )

    def predict_for_crop(
        self,
        image: Image.Image,
        crop_name: str,
        top_k: int = 3,
    ) -> LightweightDiseaseOutput:
        if self._session is None:
            raise RuntimeError("Lightweight disease ONNX classifier is not loaded.")
        canon = self.resolve_supported_crop(crop_name)
        if canon is None or canon not in self._crop_slices:
            raise LightweightUnsupportedCropError(crop_name, self._crops)

        mean = self._meta.get("imagenet_mean", [0.485, 0.456, 0.406])
        std = self._meta.get("imagenet_std", [0.229, 0.224, 0.225])
        input_size = int(self._meta.get("input_size", 224))
        x = preprocess_pil_for_mobilenet(image, mean=mean, std=std, input_size=input_size)
        logits_batch, emb_batch = self._session.run(None, {self._input_name: x})

        start_g, end_g = self._crop_slices[canon]
        crop_logits = logits_batch[0, start_g:end_g].astype(np.float32)
        emb = emb_batch[0].astype(np.float32)

        temp = float(self._temps.get(canon, 1.0))
        raw_probs = _softmax(crop_logits, temperature=1.0)
        cal_probs = _softmax(crop_logits, temperature=temp)
        order = np.argsort(-cal_probs)

        candidates: list[DiseaseCandidate] = []
        for li in order[: max(1, top_k)]:
            g_idx = start_g + int(li)
            meta_cls = self._classes[g_idx]
            candidates.append(
                DiseaseCandidate(
                    class_key=str(meta_cls["class_key"]),
                    crop=canon,
                    disease_name=str(meta_cls["disease_name"]),
                    is_healthy=bool(meta_cls.get("is_healthy", False)),
                    category_type="healthy" if meta_cls.get("is_healthy") else "disease",
                    raw_confidence=round(float(raw_probs[int(li)]), 4),
                    confidence=round(float(cal_probs[int(li)]), 4),
                )
            )

        top1 = float(cal_probs[order[0]])
        top2 = float(cal_probs[order[1]]) if len(order) > 1 else None
        margin = round(top1 - top2, 4) if top2 is not None else None

        centroid = self._centroids.get(canon)
        ood_thr = self._ood_thresholds.get(canon)
        if centroid is not None:
            emb_norm = emb / (np.linalg.norm(emb) + 1e-12)
            ood_sim = round(float(centroid @ emb_norm), 4)
            is_ood = bool(ood_thr is not None and ood_sim < ood_thr)
        else:
            ood_sim = None
            is_ood = False

        return LightweightDiseaseOutput(
            crop=canon,
            candidates=candidates,
            top1_confidence=round(top1, 4),
            top2_confidence=round(top2, 4) if top2 is not None else None,
            probability_margin=margin,
            calibration_temperature=temp,
            ood_similarity=ood_sim,
            ood_threshold=ood_thr,
            is_out_of_distribution=is_ood,
            crop_support_tier="supported",
        )
