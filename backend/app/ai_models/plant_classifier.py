from abc import ABC, abstractmethod
from dataclasses import dataclass
import gc
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any

from PIL import Image

from app.runtime_config import is_low_memory_mode
from app.schemas.plant_schema import ImageMetadata, ModelMetadata, PlantPredictionCandidate

logger = logging.getLogger(__name__)

DEFAULT_VISUAL_CUES = [
    "leaf_shape_and_margin",
    "leaf_venation_and_texture",
    "flower_morphology",
    "fruit_and_seed_structure",
    "stem_and_canopy_habit",
]

DEFAULT_BIOCLIP_MODEL_ID = os.getenv("BIOCLIP_MODEL_ID", "hf-hub:imageomics/bioclip")
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "crop_catalog.json"
DEFAULT_WEIGHTS_CACHE_DIR = Path(
    os.getenv("BIOCLIP_CACHE_DIR", str(Path(__file__).resolve().parent / "weights_cache"))
)

PROMPT_FAMILIES = ("taxonomic", "common_alias", "organ_specific")

PART_WEIGHTS: dict[str, tuple[float, float, float]] = {
    # (taxonomic, common_alias, organ_specific)
    "whole_plant": (0.35, 0.30, 0.35),
    "leaf": (0.35, 0.30, 0.35),
    "flower": (0.35, 0.30, 0.35),
    "fruit": (0.35, 0.30, 0.35),
    "stem": (0.35, 0.30, 0.35),
    "unknown": (0.40, 0.35, 0.25),
}

PART_TO_VISUAL_CUES: dict[str, list[str]] = {
    "whole_plant": DEFAULT_VISUAL_CUES,
    "leaf": ["leaf_shape_and_margin", "leaf_venation_and_texture"],
    "flower": ["flower_morphology", "stem_and_canopy_habit"],
    "fruit": ["fruit_and_seed_structure", "stem_and_canopy_habit"],
    "stem": ["stem_and_canopy_habit", "leaf_shape_and_margin"],
    "unknown": DEFAULT_VISUAL_CUES,
}

NEGATIVE_ANCHOR_DEFINITIONS: list[tuple[str, str]] = [
    (
        "non_catalog_ornamental_plant",
        "a photograph of a garden ornamental flower, cactus, fern, or houseplant that is not an Indian farm crop",
    ),
    (
        "wild_weed_or_mixed_foliage",
        "a photograph of wild roadside weeds, uncultivated grass, or mixed overlapping forest foliage",
    ),
    (
        "blurry_or_unclear_photo",
        "a blurry, out-of-focus, overexposed, or heavily shadowed unclear plant photograph",
    ),
    (
        "non_plant_background_or_object",
        "bare soil, concrete, sky, human hand, fabric, or an indoor non-plant object",
    ),
]

SYMPTOM_CUE_DEFINITIONS: list[tuple[str, str, str, str]] = [
    (
        "healthy_foliage",
        "Healthy green leaves (no visible lesions)",
        "preventive field scouting healthy crop management",
        "a close-up photograph of a healthy green agricultural plant leaf with no spots, mildew, yellowing, or pest damage",
    ),
    (
        "powdery_mildew",
        "White powdery spots / powdery mildew coating",
        "powdery mildew white powdery spots leaf fungicide preventive",
        "a plant leaf showing white powdery mildew fungal spots or flour-like white coating on the leaf surface",
    ),
    (
        "fungal_leaf_spot_blight",
        "Brown or black leaf spots / blight lesions",
        "leaf spot blight Alternaria Cercospora anthracnose dark necrotic lesions",
        "a plant leaf covered with dark brown or black circular leaf spots, fungal blight, or necrotic lesions",
    ),
    (
        "yellowing_chlorosis",
        "Yellowing, chlorosis, or mosaic mottling",
        "yellowing chlorosis mosaic virus nutrient deficiency",
        "a plant leaf showing yellow discoloration, interveinal chlorosis, or mottled yellow mosaic patterns",
    ),
    (
        "leaf_curl_viral",
        "Leaf curling, puckering, or viral distortion",
        "leaf curl virus thrips whitefly sucking pests mosaic",
        "curled, twisted, puckered, or upward-cupped agricultural plant leaves damaged by virus or sucking pests",
    ),
    (
        "rust_pustules",
        "Orange or rusty brown pustules",
        "rust disease orange pustules uredinia foliage",
        "a plant leaf with reddish-brown or orange powdery rust fungal pustules",
    ),
    (
        "wilting_necrosis",
        "Wilting, drooping, or dieback",
        "wilt root rot Fusarium bacterial wilt drooping stem dieback",
        "a wilting, drooping, or drying agricultural plant with scorched or necrotic stems and leaves",
    ),
    (
        "pest_holes_insect_damage",
        "Insect feeding holes, chew marks, or pest trails",
        "defoliator caterpillar chewing holes borer leaf miner insect pest",
        "a plant leaf with ragged insect bite holes, caterpillar chewing damage, or leaf miner tunnels",
    ),
]


@dataclass(frozen=True)
class SymptomCueOutput:
    key: str
    label: str
    similarity: float
    relative_score: float
    rag_keywords: str


@dataclass(frozen=True)
class CropCatalogEntry:
    plant_name: str
    scientific_name: str
    taxonomic_lineage: str
    aliases: list[str]
    category: str
    organ_notes: dict[str, str]


@dataclass
class ClassificationOutput:
    candidates: list[PlantPredictionCandidate]
    top1_similarity: float | None = None
    top2_similarity: float | None = None
    similarity_margin: float | None = None
    softmax_scale: float | None = None
    max_negative_similarity: float | None = None
    matched_negative_anchor: str | None = None


def load_crop_catalog(catalog_path: Path = DEFAULT_CATALOG_PATH) -> list[CropCatalogEntry]:
    with catalog_path.open("r", encoding="utf-8") as handle:
        raw_entries = json.load(handle)
    return [
        CropCatalogEntry(
            plant_name=item["plant_name"],
            scientific_name=item["scientific_name"],
            taxonomic_lineage=item.get(
                "taxonomic_lineage", f"Plantae {item['scientific_name']}"
            ),
            aliases=list(item.get("aliases", [])),
            category=item.get("category", "plant"),
            organ_notes=dict(item.get("organ_notes", {})),
        )
        for item in raw_entries
    ]


class ModelNotIntegratedError(Exception):
    """Raised when inference is requested while no plant model is loaded/available."""

    def __init__(
        self,
        message: str,
        image_metadata: ImageMetadata,
        model_info: ModelMetadata,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.image_metadata = image_metadata
        self.model_info = model_info


class BasePlantClassifier(ABC):
    """
    Interface for pretrained multi-feature plant and crop species classifiers.
    Implementations should return ranked top-K candidates so visually similar crops
    and plants can be disambiguated alongside confidence and margin thresholds.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def model_version(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        raise NotImplementedError

    @property
    def device_name(self) -> str:
        return "cpu"

    @property
    def catalog_size(self) -> int:
        return 0

    @property
    def load_error(self) -> str | None:
        return None

    @property
    def supported_visual_cues(self) -> list[str]:
        return list(DEFAULT_VISUAL_CUES)

    def get_model_info(self) -> ModelMetadata:
        return ModelMetadata(
            is_model_loaded=self.is_loaded,
            model_name=self.model_name,
            model_version=self.model_version,
            device=self.device_name,
            catalog_size=self.catalog_size,
            supported_visual_cues=self.supported_visual_cues,
            load_error=self.load_error,
        )

    def unload(self) -> None:
        """Optional hook to release model weights from memory."""
        return None

    @abstractmethod
    def predict(
        self,
        image: Image.Image,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> list[PlantPredictionCandidate]:
        """Run pretrained model inference and return ranked candidate species."""
        raise NotImplementedError

    def predict_with_diagnostics(
        self,
        image: Image.Image,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> ClassificationOutput:
        """
        Default wrapper preserving backward compatibility for subclasses implementing predict().
        """
        candidates = self.predict(image=image, plant_part=plant_part, top_k=top_k)
        top1_sim = candidates[0].similarity_score if candidates else None
        top2_sim = candidates[1].similarity_score if len(candidates) > 1 else None
        margin = (
            round(top1_sim - top2_sim, 4)
            if top1_sim is not None and top2_sim is not None
            else None
        )
        return ClassificationOutput(
            candidates=candidates,
            top1_similarity=top1_sim,
            top2_similarity=top2_sim,
            similarity_margin=margin,
        )


class UnconfiguredPlantClassifier(BasePlantClassifier):
    """
    Explicit placeholder when no classifier is configured. Never generates fake predictions.
    """

    @property
    def model_name(self) -> str:
        return "not-integrated"

    @property
    def model_version(self) -> str:
        return "0.0.0"

    @property
    def is_loaded(self) -> bool:
        return False

    def predict(
        self,
        image: Image.Image,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> list[PlantPredictionCandidate]:
        raise RuntimeError(
            "No pretrained plant identification model is integrated yet. "
            "Implement BasePlantClassifier with a real model before calling predict()."
        )


def build_prompts_for_entry(entry: CropCatalogEntry, plant_part: str) -> dict[str, str]:
    """
    Build three complementary prompts per species without leaking absent organs:
      1. taxonomic: TreeOfLife-10M aligned lineage + binomial
      2. common_alias: Common name, agricultural aliases, and binomial
      3. organ_specific: Organ-scoped description matching the requested plant_part
    """
    taxonomic_prompt = f"{entry.taxonomic_lineage}, {entry.plant_name}"

    alias_str = ", ".join(entry.aliases[:3])
    if alias_str:
        common_alias_prompt = (
            f"a photograph of {entry.plant_name}, also known as {alias_str}, "
            f"scientific name {entry.scientific_name}"
        )
    else:
        common_alias_prompt = (
            f"a photograph of {entry.plant_name}, scientific name {entry.scientific_name}"
        )

    ORGAN_PROMPT_TEMPLATES: dict[str, str] = {
        "whole_plant": "a field photograph of the entire {plant_name} ({scientific_name}) plant",
        "leaf": "a close-up photograph of the leaf of {plant_name} ({scientific_name})",
        "flower": "a photograph of the flower of {plant_name} ({scientific_name})",
        "fruit": "a photograph of the fruit of {plant_name} ({scientific_name})",
        "stem": "a photograph of the stem of {plant_name} ({scientific_name})",
        "unknown": "a photograph of {plant_name} ({scientific_name}), cultivated plant species",
    }
    template = ORGAN_PROMPT_TEMPLATES.get(plant_part, ORGAN_PROMPT_TEMPLATES["unknown"])
    base_organ_prompt = template.format(
        plant_name=entry.plant_name,
        scientific_name=entry.scientific_name,
    )
    if plant_part in ("whole_plant", "leaf", "flower", "fruit", "stem"):
        organ_note = entry.organ_notes.get(plant_part, "")
        organ_prompt = f"{base_organ_prompt}, {organ_note}" if organ_note else base_organ_prompt
    else:
        organ_prompt = base_organ_prompt

    return {
        "taxonomic": taxonomic_prompt,
        "common_alias": common_alias_prompt,
        "organ_specific": organ_prompt,
    }


class BioCLIPPlantClassifier(BasePlantClassifier):
    """
    BioCLIP (imageomics/bioclip, ViT-B/16) zero-shot plant species classifier on CPU.
    Precomputes and caches per-prompt-family L2-normalized text embeddings for all 32
    Indian crops & plants as well as out-of-catalog negative anchor prompts.
    Supports thread-safe load() and unload() to stay within Render's 512 MB RAM limit.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_BIOCLIP_MODEL_ID,
        catalog_path: Path = DEFAULT_CATALOG_PATH,
        cache_dir: Path = DEFAULT_WEIGHTS_CACHE_DIR,
        device: str = "cpu",
        softmax_scale_override: float | None = None,
    ) -> None:
        self._model_id = model_id
        self._catalog_path = catalog_path
        self._cache_dir = Path(cache_dir)
        self._device_name = device
        env_scale = os.getenv("BIOCLIP_SOFTMAX_SCALE")
        self._softmax_scale_override = (
            softmax_scale_override
            if softmax_scale_override is not None
            else (float(env_scale) if env_scale else None)
        )
        self._lock = threading.RLock()
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None
        self._catalog: list[CropCatalogEntry] = load_crop_catalog(catalog_path)
        self._text_embeddings_cache: dict[str, Any] = {}
        self._negative_anchor_embeddings: Any = None
        self._symptom_cue_embeddings: Any = None
        self._is_loaded = False
        self._load_error: str | None = None

    @property
    def model_name(self) -> str:
        return f"{self._model_id} (ViT-B-16)"

    @property
    def model_version(self) -> str:
        return "bioclip-vit-b-16"

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def catalog_size(self) -> int:
        return len(self._catalog)

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self) -> bool:
        """
        Download/load pretrained BioCLIP weights and cache all per-part prompt
        embeddings plus negative anchor embeddings. Handles failures cleanly.
        """
        with self._lock:
            if self._is_loaded:
                return True

            if is_low_memory_mode():
                self._load_error = (
                    "BioCLIP plant identification is temporarily disabled in low-memory mode "
                    "(LOW_MEMORY_MODE=true) to keep the server stable within 512 MB RAM."
                )
                self._is_loaded = False
                return False

            try:
                import open_clip
                import torch
            except ImportError as exc:
                self._load_error = (
                    f"Required BioCLIP dependencies (torch, open_clip_torch) are unavailable: {exc}"
                )
                logger.exception(self._load_error)
                self._is_loaded = False
                return False

            try:
                try:
                    torch.set_num_threads(1)
                except Exception:
                    pass

                self._cache_dir.mkdir(parents=True, exist_ok=True)
                torch_device = torch.device(self._device_name)
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self._model_id,
                    cache_dir=str(self._cache_dir),
                )
                tokenizer = open_clip.get_tokenizer(
                    self._model_id,
                    cache_dir=str(self._cache_dir),
                )
                model.eval()
                model.to(torch_device)

                self._torch = torch
                self._model = model
                self._preprocess = preprocess
                self._tokenizer = tokenizer

                self._text_embeddings_cache.clear()
                for part_key in PART_WEIGHTS:
                    self._text_embeddings_cache[part_key] = self._encode_catalog_for_part(part_key)

                self._negative_anchor_embeddings = self._encode_negative_anchors()
                self._symptom_cue_embeddings = self._encode_symptom_cues()
                self._load_error = None
                self._is_loaded = True
                gc.collect()
                logger.info(
                    "Loaded BioCLIP model '%s' on %s with %d cached crop species and %d negative anchors.",
                    self._model_id,
                    self._device_name,
                    len(self._catalog),
                    len(NEGATIVE_ANCHOR_DEFINITIONS),
                )
                return True
            except Exception as exc:
                self._model = None
                self._preprocess = None
                self._tokenizer = None
                self._text_embeddings_cache.clear()
                self._negative_anchor_embeddings = None
                self._symptom_cue_embeddings = None
                self._is_loaded = False
                self._load_error = f"Failed to load BioCLIP model '{self._model_id}': {exc}"
                gc.collect()
                logger.exception(self._load_error)
                return False

    def unload(self) -> None:
        """Safely release BioCLIP model weights and cached tensors from RAM."""
        with self._lock:
            self._model = None
            self._preprocess = None
            self._tokenizer = None
            self._text_embeddings_cache.clear()
            self._negative_anchor_embeddings = None
            self._symptom_cue_embeddings = None
            self._is_loaded = False
            gc.collect()
            if self._torch is not None:
                try:
                    if hasattr(self._torch, "cuda") and self._torch.cuda.is_available():
                        self._torch.cuda.empty_cache()
                except Exception:
                    pass
            logger.info("Unloaded BioCLIP model from memory.")

    def _encode_catalog_for_part(self, plant_part: str) -> Any:
        """
        Encode all 32 species x 3 prompt families in a single batched forward pass,
        returning a tensor of shape (num_species, 3, embed_dim).
        """
        torch = self._torch
        torch_device = torch.device(self._device_name)
        all_texts: list[str] = []
        for entry in self._catalog:
            prompt_map = build_prompts_for_entry(entry, plant_part)
            for family in PROMPT_FAMILIES:
                all_texts.append(prompt_map[family])

        with torch.no_grad():
            tokens = self._tokenizer(all_texts).to(torch_device)
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats.view(len(self._catalog), len(PROMPT_FAMILIES), -1)

    def _encode_negative_anchors(self) -> Any:
        torch = self._torch
        torch_device = torch.device(self._device_name)
        anchor_texts = [text for _, text in NEGATIVE_ANCHOR_DEFINITIONS]
        with torch.no_grad():
            tokens = self._tokenizer(anchor_texts).to(torch_device)
            feats = self._model.encode_text(tokens)
            return feats / feats.norm(dim=-1, keepdim=True)

    def _encode_symptom_cues(self) -> Any:
        torch = self._torch
        torch_device = torch.device(self._device_name)
        cue_texts = [prompt for _, _, _, prompt in SYMPTOM_CUE_DEFINITIONS]
        with torch.no_grad():
            tokens = self._tokenizer(cue_texts).to(torch_device)
            feats = self._model.encode_text(tokens)
            return feats / feats.norm(dim=-1, keepdim=True)

    def predict_symptom_cues(
        self,
        image: Image.Image,
        top_k: int = 3,
    ) -> list[SymptomCueOutput]:
        """Run zero-shot visual symptom/condition cue screening via already-loaded BioCLIP."""
        with self._lock:
            # Never auto-reload BioCLIP here; avoids reloading ~1 GB alongside EfficientNet-B0.
            if not self._is_loaded or self._model is None:
                return []
            torch = self._torch
            torch_device = torch.device(self._device_name)
            if self._symptom_cue_embeddings is None:
                self._symptom_cue_embeddings = self._encode_symptom_cues()

            image_tensor = self._preprocess(image).unsqueeze(0).to(torch_device)
            with torch.no_grad():
                image_features = self._model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                sims = (image_features @ self._symptom_cue_embeddings.T).squeeze(0)
                logit_scale = getattr(self._model, "logit_scale", None)
                scale = (
                    float(self._softmax_scale_override)
                    if self._softmax_scale_override is not None
                    else (float(logit_scale.exp().item()) if logit_scale is not None else 100.0)
                )
                rel = (scale * sims).softmax(dim=-1)
                sorted_vals, sorted_idx = torch.sort(sims, descending=True)

        k = min(max(1, top_k), len(SYMPTOM_CUE_DEFINITIONS))
        cues: list[SymptomCueOutput] = []
        for idx in sorted_idx[:k].tolist():
            key, label, keywords, _ = SYMPTOM_CUE_DEFINITIONS[idx]
            cues.append(
                SymptomCueOutput(
                    key=key,
                    label=label,
                    similarity=round(float(sims[idx].item()), 4),
                    relative_score=round(float(rel[idx].item()), 4),
                    rag_keywords=keywords,
                )
            )
        return cues

    def _get_cached_text_embeddings(self, plant_part: str) -> Any:
        part_key = plant_part if plant_part in PART_WEIGHTS else "unknown"
        if part_key not in self._text_embeddings_cache:
            with self._lock:
                if part_key not in self._text_embeddings_cache:
                    self._text_embeddings_cache[part_key] = self._encode_catalog_for_part(part_key)
        return self._text_embeddings_cache[part_key]

    def predict(
        self,
        image: Image.Image,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> list[PlantPredictionCandidate]:
        return self.predict_with_diagnostics(
            image=image,
            plant_part=plant_part,
            top_k=top_k,
        ).candidates

    def _score_image_features(
        self,
        image_features: Any,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> ClassificationOutput:
        torch = self._torch
        torch_device = torch.device(self._device_name)
        part_key = plant_part if plant_part in PART_WEIGHTS else "unknown"
        prompt_tensor = self._get_cached_text_embeddings(part_key)  # (N, 3, D)
        cues = PART_TO_VISUAL_CUES.get(part_key, DEFAULT_VISUAL_CUES)
        weights = torch.tensor(PART_WEIGHTS[part_key], device=torch_device, dtype=prompt_tensor.dtype)

        with torch.no_grad():
            flat_prompts = prompt_tensor.view(-1, prompt_tensor.shape[-1])
            per_prompt_sims = (image_features @ flat_prompts.T).view(
                len(self._catalog), len(PROMPT_FAMILIES)
            )
            aggregated_sims = (per_prompt_sims * weights.unsqueeze(0)).sum(dim=-1)  # (N,)

            if self._softmax_scale_override is not None:
                scale = float(self._softmax_scale_override)
            else:
                logit_scale = getattr(self._model, "logit_scale", None)
                scale = float(logit_scale.exp().item()) if logit_scale is not None else 100.0

            relative_scores = (scale * aggregated_sims).softmax(dim=-1)

            max_neg_sim: float | None = None
            matched_neg_label: str | None = None
            if self._negative_anchor_embeddings is not None:
                neg_sims = (image_features @ self._negative_anchor_embeddings.T).squeeze(0)
                best_neg_val, best_neg_idx = torch.max(neg_sims, dim=0)
                max_neg_sim = round(float(best_neg_val.item()), 4)
                matched_neg_label = NEGATIVE_ANCHOR_DEFINITIONS[int(best_neg_idx.item())][0]

        sorted_sims, sorted_indices = torch.sort(aggregated_sims, descending=True)
        top1_sim = round(float(sorted_sims[0].item()), 4)
        top2_sim = round(float(sorted_sims[1].item()), 4) if len(sorted_sims) > 1 else None
        sim_margin = round(top1_sim - top2_sim, 4) if top2_sim is not None else None

        k = min(max(1, top_k), len(self._catalog))
        candidates: list[PlantPredictionCandidate] = []
        for idx in sorted_indices[:k].tolist():
            entry = self._catalog[idx]
            agg_sim = round(float(aggregated_sims[idx].item()), 4)
            rel_score = round(float(relative_scores[idx].item()), 4)
            prompt_scores = {
                family: round(float(per_prompt_sims[idx, fam_idx].item()), 4)
                for fam_idx, family in enumerate(PROMPT_FAMILIES)
            }
            candidates.append(
                PlantPredictionCandidate(
                    plant_name=entry.plant_name,
                    scientific_name=entry.scientific_name,
                    confidence=rel_score,
                    similarity_score=agg_sim,
                    relative_softmax_score=rel_score,
                    prompt_scores=prompt_scores,
                    visual_cues_considered=list(cues),
                )
            )

        return ClassificationOutput(
            candidates=candidates,
            top1_similarity=top1_sim,
            top2_similarity=top2_sim,
            similarity_margin=sim_margin,
            softmax_scale=round(scale, 4),
            max_negative_similarity=max_neg_sim,
            matched_negative_anchor=matched_neg_label,
        )

    def predict_with_diagnostics(
        self,
        image: Image.Image,
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> ClassificationOutput:
        with self._lock:
            if not self._is_loaded or self._model is None:
                if not self.load():
                    raise RuntimeError(self._load_error or "BioCLIP model is not loaded.")

            torch = self._torch
            torch_device = torch.device(self._device_name)
            image_tensor = self._preprocess(image).unsqueeze(0).to(torch_device)
            with torch.no_grad():
                image_features = self._model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            return self._score_image_features(image_features, plant_part=plant_part, top_k=top_k)

    def predict_multi_with_diagnostics(
        self,
        images: list[Image.Image],
        plant_part: str = "unknown",
        top_k: int = 3,
    ) -> ClassificationOutput:
        """Average normalized BioCLIP embeddings across multiple views/photos of the same plant."""
        if not images:
            raise ValueError("At least one image must be supplied.")
        if len(images) == 1:
            return self.predict_with_diagnostics(images[0], plant_part=plant_part, top_k=top_k)

        with self._lock:
            if not self._is_loaded or self._model is None:
                if not self.load():
                    raise RuntimeError(self._load_error or "BioCLIP model is not loaded.")

            torch = self._torch
            torch_device = torch.device(self._device_name)
            batch = torch.stack([self._preprocess(img) for img in images]).to(torch_device)
            with torch.no_grad():
                feats = self._model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                avg_feat = feats.mean(dim=0, keepdim=True)
                avg_feat = avg_feat / avg_feat.norm(dim=-1, keepdim=True)
            return self._score_image_features(avg_feat, plant_part=plant_part, top_k=top_k)
