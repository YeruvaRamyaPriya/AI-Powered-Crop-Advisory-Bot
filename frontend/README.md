# KrishiMitra AI — Frontend

Modern, responsive React + TypeScript + Tailwind CSS frontend for **KrishiMitra AI – Your Intelligent Agricultural Assistant**.

## Tech Stack

- **React 19** + **TypeScript** + **Vite 6**
- **Tailwind CSS v4** (forest green & soft off-white AgriTech theme with light/dark/system mode)
- **React Router v7**
- **Axios** (typed service layer matching the FastAPI Pydantic schemas)
- **Recharts** (confidence & crop-area visualizations)
- **Lucide React** icons

## Features

1. **Landing Page (`/`)**: Hero with generated agricultural imagery, features, two-stage workflow overview, filterable 32-species Indian crop catalog, and multilingual AI assistant showcase.
2. **Authentication UI (`/login`, `/register`, `/forgot-password`)**: Full client-side validation and password visibility toggles. Clearly labeled as a **local browser preview** because the FastAPI backend does not yet provide authentication endpoints.
3. **Farmer Dashboard (`/dashboard`)**: Quick shortcuts, real live diagnosis history (empty until you run scans), active farm card, crop distribution chart (local sample farm records), knowledge shortcuts, and clearly labeled sample advisories.
4. **Plant Identification & Disease Detection (`/diagnose`)**:
   - Drag-and-drop / mobile camera image upload (JPEG/PNG/WEBP, max 10 MB)
   - Live supported-crop lookup from `GET /api/disease/supported-crops`
   - **Strict two-stage safety workflow**:
     1. Calls `POST /api/plant/identify` first (`file`, `plant_part`).
     2. Unlocks `POST /api/disease/detect` **only** when `status === "identified"` and `ready_for_disease_detection === true`.
     3. Surfaces uncertainty warnings, out-of-distribution flags, unsupported crop messages, and RAG-grounded references without inventing treatment advice.
5. **AI Agricultural Chatbot (`/chat`)**: Conversational UI supporting English, हिन्दी, and తెలుగు with Groq-powered `POST /api/chat/message`, RAG grounding toggle, `top_k` selector, suggested prompts, and expandable source citations.
6. **RAG Knowledge Base (`/knowledge`)**: Semantic search across ingested PDFs via `POST /api/knowledge/search`, displaying retrieved excerpts, document titles, page numbers, institutions, similarity scores, and safe source URLs.
7. **Farm Profile (`/farms`)**: Multi-farm management (add, edit, delete, set active) stored in `localStorage` until backend persistence endpoints exist.
8. **Settings (`/settings`)**: Profile settings, preferred language, default plant part hint, Light/Dark/System theme, notification preferences, and local data controls.

## Environment Configuration

Copy `.env.example` to `.env` (already created for local development):

```env
# Leave empty during local dev to use Vite's dev proxy (/api -> http://127.0.0.1:8000).
# This avoids CORS issues without modifying the FastAPI backend.
VITE_API_BASE_URL=
VITE_BACKEND_PROXY_TARGET=http://127.0.0.1:8000
```

> **Note on CORS**: `backend/app/main.py` does not currently register `CORSMiddleware`. Using Vite's built-in `/api` proxy (the default setup above) lets the frontend talk cleanly to `http://127.0.0.1:8000` during local development without touching the backend code.

## Getting Started

```bash
# Install dependencies
npm install

# Start development server (http://localhost:5173)
npm run dev

# Type-check and build for production
npm run build

# Preview production build
npm run preview
```

Make sure the FastAPI backend is running at `http://127.0.0.1:8000` (Swagger UI: `http://127.0.0.1:8000/docs`) for live AI features.

## Project Structure

```text
src/
├── assets/         # Generated agricultural photography
├── components/     # Reusable UI & domain components (dropzone, chat, diagnosis panels)
├── context/        # App state (localStorage) & toast notifications
├── hooks/          # Backend health status hook
├── layouts/        # PublicLayout & AppLayout (sidebar + mobile drawer)
├── pages/          # Landing, Auth, Dashboard, Diagnose, Chat, Knowledge, Farms, Settings
├── services/       # Axios client & typed FastAPI endpoint wrappers
├── types/          # Exact TypeScript mirrors of FastAPI Pydantic schemas
└── utils/          # Formatters, 32-crop catalog metadata, i18n chat prompts
```

## Endpoints Integrated

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Live backend connectivity badge |
| `POST` | `/api/plant/identify` | Stage 1 BioCLIP plant identification (`file`, `plant_part`) |
| `GET` | `/api/disease/supported-crops` | Live disease model coverage & classes |
| `POST` | `/api/disease/detect` | Stage 2 crop-conditioned disease detection (`file`, `plant_part`, `language`, `include_guidance`, `explain_with_ai`) |
| `POST` | `/api/chat/message` | Multilingual RAG-grounded Groq chat (`message`, `top_k`, `use_rag`) |
| `POST` | `/api/knowledge/search` | Semantic RAG search (`query`, `top_k`) |

## Features Awaiting Backend Support

- User authentication (login, registration, password reset)
- Cloud persistence for farm profiles & farmer settings
- Real-time weather forecasts & personalized farm alerts
- Server-side diagnosis history persistence
- Explicit `language` field on `ChatMessageRequest` (currently the backend infers reply language from the user's message text)
