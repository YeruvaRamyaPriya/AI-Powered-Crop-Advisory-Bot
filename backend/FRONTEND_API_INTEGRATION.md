# KrishiMitra AI — Frontend API Integration Guide

This document defines the exact REST API contract for integrating the **KrishiMitra AI** frontend (React / Vite) with the **FastAPI** backend. Every endpoint, parameter, schema field, validation rule, and error code below is derived directly from the live backend implementation.

---

## 1. Base URL, CORS & Environment Configuration

- **Default Local Backend URL:** `http://127.0.0.1:8000` (or `http://localhost:8000`)
- **Recommended Frontend Environment Variable (Vite):**
  ```env
  VITE_API_BASE_URL=http://127.0.0.1:8000
  ```
- **CORS Policy (`app/main.py`):**
  - Controlled strictly by backend environment variables (`ENVIRONMENT`, `CORS_ALLOWED_ORIGINS`).
  - **Development defaults** (`ENVIRONMENT=development`): `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`, `http://127.0.0.1:3000`.
  - **Production** (`ENVIRONMENT=production`): Must explicitly set `CORS_ALLOWED_ORIGINS=https://your-frontend.example.com` (comma-separated). Unrestricted `*` wildcard origins are stripped and never enabled.
  - Allowed methods: `GET`, `POST`, `OPTIONS`. Allowed headers: `Content-Type`, `Accept`, `Authorization`. `allow_credentials=false`.
- **Security:** Keep `GROQ_API_KEY` and all backend configuration solely in `backend/.env` (see `backend/.env.example`). Never include `GROQ_API_KEY` in Vite `VITE_*` variables or browser bundles.

---

## 2. Verified Endpoint Inventory

| Method | Path | Content-Type | Purpose |
|---|---|---|---|
| `GET` | `/` | `application/json` | Root welcome & running status check |
| `GET` | `/health` | `application/json` | Service liveness health check |
| `POST` | `/api/plant/identify` | `multipart/form-data` | Stage-1 BioCLIP (`ViT-B/16`) 32-crop species identification & safety gating |
| `GET` | `/api/disease/supported-crops` | `application/json` | Model metadata, 32-crop tier registry (`supported`/`experimental`/`unsupported`), & disease classes |
| `POST` | `/api/disease/detect` | `multipart/form-data` | End-to-end two-stage plant verification → disease/pest diagnosis → OOD check → RAG (+ optional Groq) |
| `POST` | `/api/chat/message` | `application/json` | Multilingual (`en`/`hi`/`te`) RAG-grounded agricultural chatbot via Groq |
| `POST` | `/api/knowledge/ingest` | `multipart/form-data` | Owner-supplied PDF ingestion (`PyMuPDF` → chunks → `multilingual-e5-small` → FAISS) |
| `POST` | `/api/knowledge/search` | `application/json` | Direct multilingual semantic search over the `82`-manual FAISS index |

---

## 3. Image Upload Requirements

Applies to **`POST /api/plant/identify`** and **`POST /api/disease/detect`** (`validate_and_preprocess_image`):
- **Form field name:** `file` (`multipart/form-data`)
- **Allowed extensions:** `.jpg`, `.jpeg`, `.png`, `.webp`
- **Allowed MIME types:** `image/jpeg`, `image/png`, `image/webp`
- **Maximum file size:** `10 MB` (`10,485,760` bytes)
- **Minimum resolution:** `64 × 64` pixels (recommended `>= 224 × 224` clear close-up)
- **Maximum decoded pixels:** `40,000,000` (decompression-bomb protection; EXIF orientation normalized server-side)
- **Validation error responses (`400` / `413` / `415` / `422`):**
  ```json
  {
    "success": false,
    "error_code": "IMAGE_TOO_SMALL",
    "message": "Image resolution (32x32) is too small. Minimum required resolution is 64x64 pixels.",
    "detail": null
  }
  ```
  Common `error_code` values: `MISSING_FILE` (`400`), `EMPTY_FILE` (`400`), `CORRUPTED_IMAGE` (`400`), `MALFORMED_IMAGE` (`400`), `CORRUPTED_IMAGE_DATA` (`400`), `FILE_TOO_LARGE` (`413`), `UNSUPPORTED_FILE_EXTENSION` (`415`), `UNSUPPORTED_MEDIA_TYPE` (`415`), `UNSUPPORTED_IMAGE_FORMAT` (`415`), `IMAGE_TOO_SMALL` (`422`).
  *(Note: `/api/plant/identify` uses `ErrorResponse` without the `success` field: `{ "error_code", "message", "detail" }`.)*

---

## 4. Detailed Endpoint Contracts

### 4.1 `GET /health`
- **Response (`200 OK`):**
  ```json
  {
    "status": "healthy"
  }
  ```

---

### 4.2 `POST /api/plant/identify`
Classifies an uploaded plant image against the curated `32`-crop Indian catalog (`BioCLIP ViT-B/16`) on CPU and evaluates uncertainty + out-of-catalog negative anchors.

- **Request (`multipart/form-data`):**
  - `file` *(required)*: Image file (`.jpg`, `.jpeg`, `.png`, `.webp`, `<= 10 MB`).
  - `plant_part` *(optional, default `"unknown"`)*: One of `"unknown" | "whole_plant" | "leaf" | "flower" | "fruit" | "stem"`.

- **Response (`200 OK` — `PlantIdentificationResponse`):**
  - `status`: `"identified" | "low_confidence" | "model_not_ready"`
  - `ready_for_disease_detection`: `boolean` — `true` **only** when BioCLIP clears all confidence/similarity/margin/out-of-catalog gates.
  - `predicted_plant`: `{ plant_name, scientific_name, confidence, similarity_score, relative_softmax_score, prompt_scores, visual_cues_considered } | null`
  - `alternative_predictions`: `PlantPredictionCandidate[]`
  - `confidence_threshold`: `number` (default `0.70`, env-configurable)
  - `threshold_note`: `string`
  - `low_confidence_guidance`: `string | null`
  - `uncertainty_reasons`: `string[]` (e.g., `["below_raw_similarity_threshold", "possible_out_of_catalog_image"]`)
  - `scoring_details`: `{ top1_similarity, top2_similarity, similarity_margin, relative_softmax_score, softmax_temperature_scale, max_negative_anchor_similarity, matched_negative_anchor, out_of_catalog_suspected, probability_calibration_notice }`
  - `thresholds_applied`: `{ confidence_threshold, min_raw_similarity, min_similarity_margin, negative_anchor_margin, out_of_catalog_check_enabled, calibration_status }`
  - `plant_part_hint`: `PlantPartHint`
  - `image_metadata`: `{ filename, content_type, detected_format, width, height, color_mode, file_size_bytes }`
  - `model_info`: `{ is_model_loaded, model_name, model_version, device, catalog_size, supported_visual_cues, score_disclaimer, load_error }`
  - `message`: `string`

- **Model-Not-Ready (`503 Service Unavailable` — `PlantModelNotReadyResponse`):**
  Returned when BioCLIP weights failed to load (`error_code: "MODEL_NOT_READY"`).

---

### 4.3 `GET /api/disease/supported-crops`
Returns the loaded disease classifier metadata, the 32-crop **Support Tier Registry**, and all class keys grouped by crop.

- **Response (`200 OK` — `SupportedCropsResponse`):**
  ```json
  {
    "model_info": {
      "is_model_loaded": true,
      "model_version": "multicrop_v1_phase5_calibrated",
      "architecture": "efficientnet_b0",
      "head_type": "hierarchical",
      "calibration_method": "constrained_per_crop_temperature_scaling (T>=1.0; preserved T=1.0 with label-smoothing=0.04)",
      "ood_method": "domain_robust_hybrid (logit_energy_p02 + cosine_floor_0.30)",
      "device": "cpu",
      "supported_crops": ["Black Gram", "Chilli", "Citrus", "Cotton", "Groundnut", "Sugarcane", "Tomato"],
      "experimental_crops": ["Banana", "Guava", "Maize", "Onion", "Potato", "Rice", "Wheat"],
      "unsupported_crops": ["Brinjal", "Cabbage", "... (18 BioCLIP crops total)"],
      "crop_support_registry": {
        "Black Gram": "supported",
        "Potato": "experimental",
        "Mango": "unsupported"
      },
      "class_count": 91,
      "dataset_source": "Multi-Crop Verified Open Agricultural Compilation (PlantVillage + 16 CC BY 4.0 Datasets)",
      "dataset_license": "CC BY-SA 3.0 / CC BY 4.0 (see dataset/multicrop_audit_report.json)",
      "load_error": null
    },
    "classes_by_crop": {
      "Tomato": [
        {
          "class_key": "Tomato___Early_blight",
          "disease_name": "Early Blight",
          "is_healthy": false,
          "category_type": "disease",
          "support_status": "supported"
        }
      ]
    }
  }
  ```

- **Frontend UX Rules for Crop Tiers:**
  - **`supported` (7 crops):** Standard display with confidence, OOD badge, and RAG citations.
  - **`experimental` (7 crops):** Model predicts crop-conditioned classes, sets `crop_support_tier: "experimental"` (`supported_for_disease_detection: false`), and appends a warning in `confidence_calibration_note` & `message`. Show a clear **"Experimental Coverage — Verify with KVK"** badge in UI.
  - **`unsupported` (18 crops):** Disease head does not execute (`disease_detection_executed: false`, `status: "unsupported_crop"`). Display the identified BioCLIP plant + retrieved NIPHM RAG fallback guidance if available.

---

### 4.4 `POST /api/disease/detect`
Executes the full pipeline: **Image Validation → BioCLIP Identification → BioCLIP Gate → Crop-Conditioned Disease Head → Hybrid Energy+Cosine OOD & Margin Gates → Crop-Locked RAG → Optional Groq Explanation**.

- **Request (`multipart/form-data`):**
  - `file` *(required)*: Image file (`.jpg`, `.jpeg`, `.png`, `.webp`, `<= 10 MB`).
  - `plant_part` *(optional, default `"unknown"`)*: `"unknown" | "whole_plant" | "leaf" | "flower" | "fruit" | "stem"`.
  - `language` *(optional, default `"en"`)*: `"en" | "hi" | "te"`.
  - `include_guidance` *(optional, default `true`)*: `boolean` — whether to fetch NIPHM RAG guidance.
  - `explain_with_ai` *(optional, default `false` on raw endpoint; frontend diagnosis flow sets `true`)*: `boolean` — summarizes retrieved NIPHM evidence via Groq into the 8 structured farmer sections without inventing pesticides/dosages.
  - `location_name` *(optional)*: `string` — town/district name (e.g. `"Guntur, Andhra Pradesh"`) for optional Section 5 live weather context.
  - `latitude` / `longitude` *(optional)*: `number` — GPS coordinates for local Open-Meteo weather lookup; if omitted or offline, diagnosis still succeeds with `weather.status = "unavailable"`.

- **Response (`200 OK` — `DiseaseDetectResponse`):**
  - `success`: `boolean` (`true`)
  - `status`: One of:
    1. `"detected"`: Disease/pest/deficiency/abiotic class identified above confidence (`0.60`), margin (`0.15`), and OOD gates.
    2. `"healthy_detected"`: Visual screen matches the crop's `Healthy` class cleanly.
    3. `"uncertain_disease"`: Triggered if `is_out_of_distribution == true`, `confidence < 0.60`, or `margin < 0.15`. **Frontend must show `low_confidence_guidance` (KVK referral warning) and must NOT display treatment instructions as confirmed.**
    4. `"unsupported_crop"`: Identified BioCLIP crop is outside the 14 trained disease crops.
    5. `"plant_identification_uncertain"`: BioCLIP `ready_for_disease_detection` was `false`; disease stage skipped.
  - `disease_detection_executed`: `boolean`
  - `identified_crop`: `string | null`
  - `supported_for_disease_detection`: `boolean` (`true` for the `7` `"supported"` crops; `false` for `"experimental"` or `"unsupported"`)
  - `crop_support_tier`: `"supported" | "experimental" | "unsupported"`
  - `predicted_disease`: `{ class_key, crop, disease_name, is_healthy, category_type, raw_confidence, confidence } | null`
  - `alternative_diseases`: `DiseaseCandidate[]` (max 2 alternatives, strictly from the same crop)
  - `confidence_threshold`: `number` (`0.60` default)
  - `min_margin`: `number` (`0.15` default)
  - `probability_margin`: `number | null`
  - `calibration_temperature`: `number | null` (`>= 1.0`)
  - `ood_similarity`: `number | null` (cosine similarity to `val` class centroids)
  - `ood_threshold`: `number | null` (`0.30` floor)
  - `logit_energy`: `number | null`
  - `ood_energy_threshold`: `number | null` (`val` 2nd-percentile floor)
  - `is_out_of_distribution`: `boolean`
  - `confidence_calibration_note`: `string | null`
  - `uncertainty_reasons`: `string[]` (e.g., `["out_of_distribution_image"]`, `["below_disease_confidence_threshold"]`, `["below_disease_probability_margin"]`)
  - `low_confidence_guidance`: `string | null` *(includes explicit KVK / agricultural officer referral)*
  - `weather`: `{ available, status: "available" | "unavailable", location_name, latitude, longitude, temperature_c, relative_humidity_pct, precipitation_mm, rain_mm, wind_speed_kmh, weather_condition, observed_at, source_provider, message } | null`
  - `agricultural_guidance`: `{ summary, language, rag_grounded, insufficient_evidence, knowledge_base_status, structured_sections: { crop_name, observed_symptoms, possible_disease, contributing_factors, weather_observations, preventive_measures, recommended_next_steps, expert_consultation } | null, sources, retrieved_excerpts, ai_explanation_used, ai_model, nonchemical_priority_notice } | null`
  - `plant_identification`: Full nested `PlantIdentificationResponse`
  - `image_metadata`, `model_info`, `message`

- **HTTP `503` Errors:**
  - `error_code: "MODEL_NOT_READY"` (BioCLIP unloaded) or `error_code: "DISEASE_MODEL_NOT_READY"` (Disease weights unloaded).

---

### 4.5 `POST /api/chat/message`
RAG-grounded multilingual (`en`, `hi`, `te`) agricultural chatbot backed by `Groq` (`llama-3.3-70b-versatile`) and the `82`-manual NIPHM FAISS store.

- **Request (`application/json` — `ChatMessageRequest`):**
  ```json
  {
    "message": "टमाटर की फसल में प्रमुख कीट कौन से हैं?",
    "top_k": 4,
    "use_rag": true
  }
  ```
  - `message` *(required)*: `1..2000` chars (non-whitespace).
  - `top_k` *(optional, default `4`)*: `1..10`.
  - `use_rag` *(optional, default `true`)*: `boolean`.

- **Response (`200 OK` — `ChatMessageResponse`):**
  ```json
  {
    "success": true,
    "reply": "...",
    "model": "llama-3.3-70b-versatile",
    "rag_grounded": true,
    "knowledge_base_status": "grounded",
    "sources": [
      {
        "document_title": "AESA based IPM - Tomato (Package No. 18)",
        "source_organization": "NIPHM / ICAR-NCIPM",
        "page_number": 19,
        "source_url": "https://niphm.gov.in/IPMPackages/Tomato.pdf",
        "similarity_score": 0.8412
      }
    ],
    "evidence_notice": null
  }
  ```
  - `knowledge_base_status` values: `"grounded" | "no_relevant_evidence" | "retrieval_unavailable" | "disabled"`.
  - **No-evidence / Crop-mismatch behavior:** If an un-ingested crop (e.g. Saffron) or low-similarity query retrieves no crop-matching passages (`>= 0.75` + deterministic crop check), `rag_grounded=false`, `knowledge_base_status="no_relevant_evidence"`, `sources=[]`, and `evidence_notice` warns that no verified institutional evidence matched.
  - **Error responses (`400`, `422`, `429`, `502`, `503`, `504`):** `ChatErrorResponse` `{ "success": false, "error_code": "...", "message": "..." }` — never leaks `GROQ_API_KEY`.

---

### 4.6 `POST /api/knowledge/search` & `POST /api/knowledge/ingest`
- **`POST /api/knowledge/search` (`application/json`):**
  - Request: `{ "query": "What integrated pest management practices are recommended for rice?", "top_k": 5 }` (`query`: `1..1000` chars; `top_k`: `1..20`).
  - Response: `{ "success": true, "query": "...", "top_k": 5, "total_results": N, "results": RetrievedKnowledgeChunk[], "embedding_model": "intfloat/multilingual-e5-small", "message": "..." }`.
  - Each chunk contains `chunk_text`, `document_title`, `document_name`, `page_number`, `chunk_index`, `similarity_score`, `ranking_score`, `content_category`, `quality_status`, `source_organization`, `publication_date`, `source_url`, `provenance_notice`.
- **`POST /api/knowledge/ingest` (`multipart/form-data`):**
  - Admin/owner ingestion endpoint accepting PDF (`<= 50 MB`, non-scanned `>= 20` extractable chars/doc).
  - Form fields: `file` *(required PDF)*, plus optional `document_title`, `source_organization`, `publication_date`, `source_url`.
  - Rejects duplicate files by SHA-256 (`409 CONFLICT`, `error_code: "DUPLICATE_DOCUMENT"`) and image-only PDFs (`422`, `needs_ocr: true`).

---

## 5. Frontend Integration Examples (`fetch` / React)

```javascript
const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

// 1. Health check
export async function checkBackendHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json(); // { status: "healthy" }
}

// 2. Fetch crop support registry (supported / experimental / unsupported)
export async function getSupportedCrops() {
  const res = await fetch(`${API_BASE}/api/disease/supported-crops`);
  if (!res.ok) throw new Error(`Failed to fetch supported crops: ${res.status}`);
  return res.json();
}

// 3. Full two-stage disease & pest detection + RAG (+ optional Groq summary)
export async function detectCropDisease(imageFile, {
  plantPart = "leaf",
  language = "en",
  includeGuidance = true,
  explainWithAi = false,
} = {}) {
  const formData = new FormData();
  formData.append("file", imageFile);
  formData.append("plant_part", plantPart);
  formData.append("language", language);
  formData.append("include_guidance", String(includeGuidance));
  formData.append("explain_with_ai", String(explainWithAi));

  const res = await fetch(`${API_BASE}/api/disease/detect`, {
    method: "POST",
    body: formData, // Do NOT set Content-Type manually; browser adds multipart boundary
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || `Disease detection error (${res.status})`);
  }
  return data;
}

// 4. Multilingual agricultural chatbot (English / Hindi / Telugu)
export async function sendChatMessage(message, { topK = 4, useRag = true } = {}) {
  const res = await fetch(`${API_BASE}/api/chat/message`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, top_k: topK, use_rag: useRag }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || `Chat error (${res.status})`);
  }
  return data;
}
```

### Recommended UI Rendering Rules
1. Render **RAG citations** cleanly when `sources.length > 0`: show `document_title`, `source_organization`, `Page {page_number}`, and clickable `source_url` (when present) with `similarity_score`.
2. When `status === "uncertain_disease"` or `status === "plant_identification_uncertain"` or `is_out_of_distribution === true`, prominently highlight `low_confidence_guidance` (KVK referral) and hide disease diagnosis badges as confirmed results.
3. When `crop_support_tier === "experimental"`, display an advisory banner noting limited field/sample validation alongside `confidence_calibration_note`.
