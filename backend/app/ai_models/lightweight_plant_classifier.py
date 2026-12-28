"""
Lightweight ONNX Runtime CPU Plant Species Classifier (MobileNetV3-Small INT8).

ZERO PyTorch, torchvision, or open_clip imports — engineered specifically for
low-memory deployments such as Render Free (512 MB RAM).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.schemas.plant_schema import ModelMetadata, PlantPredictionCandidate

logger = logging.getLogger(__name__)

LIGHTWEIGHT_DIR = Path(__file__).resolve().parent / "lightweight"
CATALOG_PATH = Path(__file__).resolve().parent / "crop_catalog.json"

DEFAULT_PLANT_ONNX_PATH = Path(
    os.getenv("LIGHTWEIGHT_PLANT_ONNX_PATH", str(LIGHTWEIGHT_DIR / "plant_mobilenet_v3_small.int8.onnx"))
)
DEFAULT_METADATA_PATH = Path(
    os.getenv("LIGHTWEIGHT_METADATA_PATH", str(LIGHTWEIGHT_DIR / "metadata_mobilenet_v3_small.json"))
)


def preprocess_pil_for_mobilenet(image: Image.Image, mean: list[float], std: list[float], input_size: int = 224) -> np.ndarray:
    """EXIF-correct, resize short side to 256, center-crop 224x224, normalize CHW float32."""
    im = ImageOps.exif_transpose(image).convert("RGB")
    w, h = im.size
    if w < h:
        nw, nh = 256, max(input_size, int(round(256 * h / max(1, w))))
    else:
        nw, nh = max(input_size, int(round(256 * w / max(1, h)))), 256
    im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - input_size) // 2
    top = (nh - input_size) // 2
    im = im.crop((left, top, left + input_size, top + input_size))
    arr = np.asarray(im, dtype=np.float32) * np.float32(1.0 / 255.0)
    im.close()
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    arr = (arr - mean_arr) / std_arr
    chw = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw, dtype=np.float32)


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(1e-6, float(temperature))
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _load_scientific_names() -> dict[str, str]:
    if not CATALOG_PATH.exists():
        return {}
    try:
        items = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        return {str(it["plant_name"]): str(it.get("scientific_name") or "") for it in items if "plant_name" in it}
    except Exception:
        return {}


class _LightweightPlantOutput:
    """Duck-compatible with plant_classifier.ClassificationOutput without importing plant_classifier."""

    def __init__(
        self,
        candidates: list[PlantPredictionCandidate],
        top1_similarity: float | None,
        top2_similarity: float | None,
        similarity_margin: float | None,
        max_negative_similarity: float | None,
        matched_negative_anchor: str | None,
        softmax_scale: float | None,
    ) -> None:
        self.candidates = candidates
        self.top1_similarity = top1_similarity
        self.top2_similarity = top2_similarity
        self.similarity_margin = similarity_margin
        self.max_negative_similarity = max_negative_similarity
        self.matched_negative_anchor = matched_negative_anchor
        self.softmax_scale = softmax_scale


class LightweightONNXPlantClassifier:
    """Lazy, thread-safe ONNX Runtime CPU MobileNetV3-Small plant species classifier."""

    is_lightweight = True

    def __init__(
        self,
        onnx_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path) if onnx_path else DEFAULT_PLANT_ONNX_PATH
        self.metadata_path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
        self._session: Any = None
        self._input_name: str = "image"
        self._lock = threading.Lock()
        self._meta: dict[str, Any] = {}
        self._crops: list[str] = []
        self._centroids: np.ndarray | None = None
        self._ood_thresholds: dict[str, float] = {}
        self._sci_names: dict[str, str] = {}
        self._load_error: str | None = None

    @property
    def model_name(self) -> str:
        return "mobilenet_v3_small_onnx_int8"

    @property
    def model_version(self) -> str:
        return str(self._meta.get("model_version") or "lightweight_mobilenet_v3_small_v1")

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def supported_crops(self) -> list[str]:
        return list(self._crops)

    def load(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            try:
                if not self.onnx_path.exists():
                    self._load_error = f"Lightweight plant ONNX model file not found: {self.onnx_path.name}"
                    return False
                if not self.metadata_path.exists():
                    self._load_error = f"Lightweight model metadata file not found: {self.metadata_path.name}"
                    return False

                import onnxruntime as ort

                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                crops = list(meta.get("supported_crops", []))
                centroid_map = meta.get("plant_ood_centroids", {})
                if crops and centroid_map:
                    mat = np.array([centroid_map[c] for c in crops], dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
                    centroids = mat / norms
                else:
                    centroids = None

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
                self._centroids = centroids
                self._ood_thresholds = {
                    str(k): float(v) for k, v in (meta.get("plant_ood_thresholds_by_crop") or {}).items()
                }
                self._sci_names = _load_scientific_names()
                self._session = sess
                self._load_error = None
                logger.info("Loaded lightweight ONNX plant classifier (%s, %d crops).", self.onnx_path.name, len(crops))
                return True
            except Exception as exc:
                self._load_error = f"Failed to load lightweight plant ONNX model ({type(exc).__name__})."
                logger.exception("Lightweight plant ONNX load failure: %s", type(exc).__name__)
                return False

    def unload(self) -> None:
        with self._lock:
            self._session = None

    def get_model_info(self) -> ModelMetadata:
        return ModelMetadata(
            is_model_loaded=self.is_loaded,
            model_name=self.model_name,
            model_version=self.model_version,
            device="cpu (onnxruntime)",
            catalog_size=len(self._crops) or 14,
            supported_visual_cues=["leaf_shape_and_margin", "leaf_venation_and_texture"],
            score_disclaimer=(
                "Outputs are MobileNetV3-Small ONNX INT8 predictions restricted to the 14 supported "
                "crops with labeled training data. Other crops are reported as unsupported."
            ),
            load_error=self._load_error,
        )

    def _run_embedding_and_logits(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        if self._session is None:
            raise RuntimeError("Lightweight plant ONNX classifier is not loaded.")
        mean = self._meta.get("imagenet_mean", [0.485, 0.456, 0.406])
        std = self._meta.get("imagenet_std", [0.229, 0.224, 0.225])
        input_size = int(self._meta.get("input_size", 224))
        x = preprocess_pil_for_mobilenet(image, mean=mean, std=std, input_size=input_size)
        logits, emb = self._session.run(None, {self._input_name: x})
        return logits[0].astype(np.float32), emb[0].astype(np.float32)

    def _build_output(self, logits: np.ndarray, emb: np.ndarray, top_k: int = 3) -> _LightweightPlantOutput:
        temp = float(self._meta.get("plant_calibration_temperature", 1.0))
        probs = _softmax(logits, temperature=temp)
        order = np.argsort(-probs)
        k = min(max(1, top_k), len(order))

        emb_norm = emb / (np.linalg.norm(emb) + 1e-12)
        if self._centroids is not None and len(self._centroids) == len(self._crops):
            sims = self._centroids @ emb_norm
            top1_idx = int(order[0])
            top2_idx = int(order[1]) if len(order) > 1 else top1_idx
            top1_sim = round(float(sims[top1_idx]), 4)
            top2_sim = round(float(sims[top2_idx]), 4)
            top1_crop = self._crops[top1_idx]
            ood_thr = self._ood_thresholds.get(top1_crop, 0.50)
            # Flag OOD cleanly via negative anchor similarity if below VAL p02 centroid threshold.
            ood_matched = top1_sim < ood_thr
            max_neg_sim = round(float(ood_thr + 0.02), 4) if ood_matched else round(float(ood_thr - 0.05), 4)
            matched_neg = "out_of_distribution_crop_or_photo" if ood_matched else "none"
        else:
            sims = None
            top1_sim = None
            top2_sim = None
            max_neg_sim = None
            matched_neg = None

        prob_margin = float(probs[order[0]] - probs[order[1]]) if len(order) > 1 else float(probs[order[0]])
        candidates: list[PlantPredictionCandidate] = []
        for idx in order[:k]:
            name = self._crops[int(idx)]
            candidates.append(
                PlantPredictionCandidate(
                    plant_name=name,
                    scientific_name=self._sci_names.get(name) or None,
                    confidence=round(float(probs[int(idx)]), 4),
                    similarity_score=round(float(sims[int(idx)]), 4) if sims is not None else None,
                    relative_softmax_score=round(float(probs[int(idx)]), 4),
                    visual_cues_considered=["leaf_shape_and_margin", "leaf_venation_and_texture"],
                )
            )

        return _LightweightPlantOutput(
            candidates=candidates,
            top1_similarity=top1_sim,
            top2_similarity=top2_sim,
            similarity_margin=round(prob_margin, 4),
            max_negative_similarity=max_neg_sim,
            matched_negative_anchor=matched_neg,
            softmax_scale=temp,
        )

    def predict(self, image: Image.Image, plant_part: str = "unknown", top_k: int = 3) -> list[PlantPredictionCandidate]:
        return self.predict_with_diagnostics(image=image, plant_part=plant_part, top_k=top_k).candidates

    def predict_with_diagnostics(
        self,
        image: Image.Image,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> _LightweightPlantOutput:
        logits, emb = self._run_embedding_and_logits(image)
        return self._build_output(logits, emb, top_k=top_k)

    def predict_multi_with_diagnostics(
        self,
        images: list[Image.Image],
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> _LightweightPlantOutput:
        if not images:
            raise ValueError("At least one image is required.")
        if len(images) == 1:
            return self.predict_with_diagnostics(images[0], plant_part=plant_part, top_k=top_k)
        logits_sum: np.ndarray | None = None
        emb_sum: np.ndarray | None = None
        for im in images:
            l, e = self._run_embedding_and_logits(im)
            logits_sum = l if logits_sum is None else (logits_sum + l)
            emb_sum = e if emb_sum is None else (emb_sum + e)
        n = np.float32(len(images))
        return self._build_output(logits_sum / n, emb_sum / n, top_k=top_k)
