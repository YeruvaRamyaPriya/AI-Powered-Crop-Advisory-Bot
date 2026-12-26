# KrishiMitra AI — Intelligent Agricultural Assistant

KrishiMitra AI is a full-stack agricultural AI assistant built for Indian farmers with a **FastAPI + PyTorch + BioCLIP + FAISS RAG + Groq LLM** backend and a **React + TypeScript + Vite + Tailwind CSS** frontend, supporting **English, Hindi (हिन्दी), and Telugu (తెలుగు)**.

> **Agricultural Safety Notice:** Visual screening results and RAG-grounded advisories support field decision-making by prioritizing cultural, mechanical, and biological control methods. Always verify plant disease diagnoses and any chemical interventions or dosages with your local Krishi Vigyan Kendra (KVK) or agricultural extension officer.

---

## 1. Problem Statement & Proposed Solution

### Problem Statement
Farmers often capture crop photographs in varying field lighting, angles, or as detached symptomatic leaves where similar-looking symptoms lead naive single-stage image classifiers to hallucinate diseases from the wrong crop or output uncalibrated predictions without trustworthy, localized action plans.

### Proposed Solution
KrishiMitra AI enforces a **multi-stage verification and safety pipeline**:
1. **Image Validation & Photo Quality Diagnostics:** Checks file format, integrity, resolution, EXIF orientation, blur (Laplacian variance), lighting exposure, and foliage visibility before inference.
2. **Stage 1 — Species Identification (BioCLIP ViT-B-16):** Identifies the crop across a curated 32-species Indian crop catalog with multi-gate uncertainty checks (`raw similarity`, `top-1/top-2 margin`, `relative softmax`, and out-of-catalog negative anchors). Supports multi-photo angle averaging and an assisted **Farmer-Confirmed Crop** fallback (strictly labeled as farmer-confirmed when BioCLIP is uncertain).
3. **Stage 2 — Crop-Conditioned Disease Screening:**
   - **7 Supported + 7 Experimental Crops (`phase5_calibrated_classifier.pt`, 91 classes):** Hierarchical EfficientNet-B0 masks logits strictly to the verified crop's own disease/healthy/pest classes, applying constrained per-crop calibration (`T >= 1.0`), hybrid OOD checks (logit energy + cosine floor), and stricter experimental uncertainty gates (`0.70 / 0.20`).
   - **18 Remaining Catalog Crops:** Zero-shot **BioCLIP visual symptom cue screening** paired with optional farmer-observed symptom notes + official NIPHM RAG manuals (explicitly tagged `advisory_mode=true` so trained classifier scores are never fabricated).
4. **Stage 3 — NIPHM RAG + Live Weather + 8-Section Advisory:** Retrieves crop-validated passages from **82 official NIPHM IPM manuals** (`intfloat/multilingual-e5-small` + FAISS CPU, `6,178` vectors), attaches live **Open-Meteo** current observations & 3-day outlook, and uses Groq LLM (`openai/gpt-oss-120b` / configurable) to synthesize a structured **8-section report** in English, Hindi, or Telugu.

---

## 2. Implemented Features

- **Real Farmer Authentication & Persistent Workspace (`SQLite`):** Sign Up, Sign In, Password Change, Forgot/Reset Password, Server-side Token Revocation (`POST /api/auth/logout`), `scrypt` hashed passwords, and signed HMAC-SHA256 JWT sessions.
- **User-Isolated Farm Profiles & Diagnosis History:** Multi-farm CRUD (`/api/farms`), persisted diagnosis records (`/api/history`), and authenticated image retrieval (`/api/history/{id}/image`) allowing past 8-section reports to be reopened from the dashboard.
- **32-Crop Identification & Screening:** Supports single-photo and multi-photo uploads, blur/lighting feedback, supported/experimental/zero-shot tier badges, and symptom chips.
- **Multilingual Chatbot & Voice UI:** Context-grounded RAG chatbot (`/chat`) and speech-enabled assistant (`/voice`) in English, Hindi, and Telugu.
- **Semantic Knowledge Base Search (`/knowledge`):** Search across indexed NIPHM IPM PDFs with page numbers, issuing institutions, official source URLs, and similarity scores.

---

## 3. AI Models & Roles

| Component | Model / Engine | Role |
| :--- | :--- | :--- |
| Plant Species & Zero-Shot Symptom Screening | `hf-hub:imageomics/bioclip` (`ViT-B-16` via OpenCLIP) | Curated 32-crop identification, OOC negative-anchor checks, and zero-shot symptom cues on CPU. |
| Crop-Conditioned Disease Classifier | EfficientNet-B0 (`phase5_calibrated_classifier.pt`, hierarchical) | 91 disease/pest/healthy classes across 7 supported + 7 experimental crops with hybrid OOD gating. |
| Multilingual Knowledge Retrieval | `intfloat/multilingual-e5-small` + FAISS CPU (`6,178` vectors) | Multilingual semantic retrieval over 82 official NIPHM IPM manuals in EN, HI, and TE. |
| Advisory & Chatbot Synthesis | Groq Async API (`openai/gpt-oss-120b` / `llama-3.3-70b-versatile`) | Grounded 8-section formatting and farmer-friendly multilingual answers without inventing citations. |
| Weather & Forecast | Open-Meteo Forecast & Geocoding APIs | Live field temperature, humidity, rainfall, wind, and 3-day outlook (graceful fallback if offline). |

---

## 4. Technology Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, PyTorch, Torchvision, OpenCLIP, Sentence Transformers, FAISS CPU, PyMuPDF, Pillow, NumPy, HTTPX, Groq SDK, SQLite (`sqlite3`).
- **Frontend:** React 19, TypeScript, Vite 6, Tailwind CSS v4, React Router v7, Axios, Recharts, Lucide React.

---

## 5. Folder Structure

```text
KrishiMitra-AI-Complete/
├── .gitignore
├── README.md
├── backend/
│   ├── app/
│   │   ├── ai_models/          # BioCLIP & EfficientNet-B0 wrappers, crop_catalog.json, disease_weights/
│   │   ├── db/                 # SQLite schema & connection factory
│   │   ├── rag/                # PDF loader, chunker, E5 embeddings, FAISS vector store, quality/crop filters
│   │   ├── routes/             # FastAPI routers (auth, farmer workspace, plant, disease, weather, chat, knowledge)
│   │   ├── schemas/            # Pydantic request/response contracts
│   │   └── services/           # Business logic, image validation/quality, Open-Meteo weather, Groq RAG
│   ├── dataset/labeled_dataset/# Attribution & dataset sources provenance CSV/README (raw images excluded)
│   ├── experiments/            # Prompt ablation & tree-aware BioCLIP experiment reports
│   ├── knowledge_base/
│   │   └── vector_store/       # Pre-indexed FAISS index (9.05 MB) & metadata JSONs (11.93 MB)
│   ├── scripts/                # Evaluation & training utilities
│   ├── tests/                  # Pytest regression & integration suite (60 tests)
│   ├── .env.example            # Backend environment variable template
│   ├── FRONTEND_API_INTEGRATION.md
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── components/         # UI primitives, DiagnosisResultPanel, ImageDropzone, ProtectedRoute, VoiceOrb
    │   ├── context/            # AppContext & ToastContext
    │   ├── hooks/              # Backend health & Web Speech hooks
    │   ├── layouts/            # Public & Workspace layouts
    │   ├── pages/              # Landing, Auth, Dashboard, Diagnose, Chat, Voice, Knowledge, FarmProfile, Settings
    │   ├── services/           # Typed Axios API clients
    │   ├── types/              # TypeScript API & app types
    │   └── utils/              # Multilingual EN/HI/TE dictionaries, formatters, crop catalog
    ├── .env.example            # Frontend Vite API URL template
    ├── index.html
    ├── package.json
    ├── package-lock.json
    └── vite.config.ts
```

> **Large Assets Note:** HuggingFace caches (`weights_cache/` ~571 MB, `model_cache/` ~470 MB), Python `venv/` (~1.5 GB), `node_modules/` (~147 MB), raw training datasets (~3.26 GB), and the 83 raw NIPHM PDFs (~406 MB; source URLs preserved in `knowledge_base/vector_store/documents_registry.json`) are excluded from this repository/ZIP. Model weights `phase5_calibrated_classifier.pt` (`51.40 MB`) and `disease_classifier.pt` (`18.10 MB`) plus `vector_store/` (`20.98 MB`) are included; consider tracking `*.pt` and `*.faiss` via **Git LFS** before pushing to GitHub.

---

## 6. Installation & Setup

### Prerequisites
- Python **3.11** (Windows / Linux / macOS)
- Node.js **18+** and `npm`
- A free or paid **Groq API Key** (for LLM explanations & chat)

### Backend Setup

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` and set your secrets:
- `GROQ_API_KEY=<your_groq_api_key>`
- `GROQ_MODEL=openai/gpt-oss-120b` (or `llama-3.3-70b-versatile`)
- `AUTH_SECRET_KEY=<long_random_signing_secret>`
- `HF_HUB_OFFLINE=1` *(leave unset or `0` on first run so BioCLIP & `multilingual-e5-small` download into local cache automatically; set to `1` once cached)*

### Frontend Setup

```powershell
cd frontend
npm install
Copy-Item .env.example .env
```

Verify `frontend/.env` points cleanly to your backend:
```env
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_BACKEND_PROXY_TARGET=http://127.0.0.1:8000
```

---

## 7. Running the Application

1. **Start Backend** (runs on `http://127.0.0.1:8000`, Swagger UI at `/docs`):
   ```powershell
   cd backend
   .\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Frontend** (runs on `http://localhost:5173`):
   ```powershell
   cd frontend
   npm run dev
   ```

### Running Verification Tests & Builds

```powershell
# Backend tests (in backend/ with venv activated)
.\venv\Scripts\python.exe -m pytest -q

# Frontend production TypeScript check + bundle
cd frontend
npm run build
```

---

## 8. API Endpoints Overview

| Method | Endpoint | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/`, `/health` | Public | Health & service status check |
| `POST` | `/api/auth/signup`, `/login`, `/forgot-password`, `/reset-password` | Public | Account registration, login, password reset |
| `GET`/`PATCH`/`POST` | `/api/auth/me`, `/change-password`, `/logout` | Bearer JWT | Profile, language preference sync, token revocation |
| `GET`/`POST`/`PUT`/`DELETE` | `/api/farms`, `/api/farms/{farm_id}` | Bearer JWT | User-isolated farm profile management |
| `GET`/`POST`/`DELETE` | `/api/history`, `/api/history/{id}`, `/api/history/{id}/image` | Bearer JWT | User-isolated diagnosis history & protected image access |
| `POST` | `/api/plant/identify` | Public | Single/multi-photo BioCLIP species ID & quality diagnostics |
| `GET` | `/api/disease/supported-crops` | Public | Live 14 trained crops, 91 classes & 32-crop registry |
| `POST` | `/api/disease/detect` | Public | Two-stage classification, zero-shot screening, 8-section NIPHM advisory |
| `GET` | `/api/weather/current` | Public | Open-Meteo current observations & 3-day outlook |
| `POST` | `/api/chat/message` | Public | RAG-grounded multilingual chatbot (EN / HI / TE) |
| `POST` | `/api/knowledge/ingest`, `/api/knowledge/search` | Public | PDF ingestion & semantic FAISS passage search |

---

## 9. Current Limitations & Future Enhancements

### Current Limitations
- Controlled PlantVillage laboratory images score much higher on disease models (~98% in Phase 4 baseline) than in-the-wild PlantDoc field photographs (~24.7% prior domain gap before Phase 5.1 field-augmentation tuning). Experimental crops enforce stricter confidence (`0.70`) and margin (`0.20`) gates and require KVK verification.
- Zero-shot bio-screening for the 18 remaining catalog crops produces symptom cues and NIPHM advisory guidance—not calibrated EfficientNet-B0 class probabilities.
- Outbound email SMTP for automated forgot-password link delivery is not configured out-of-the-box; reset tokens are recorded in SQLite without outbound email.

### Future Enhancements
- Collect curated Indian field datasets to expand trained hierarchical heads from 14 to all 32 catalog crops.
- Integrate SMS/email OTP delivery for password resets and offline PWA diagnosis queueing.
