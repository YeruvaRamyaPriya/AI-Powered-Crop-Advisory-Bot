# KrishiMitra AI Knowledge Base (RAG Phase 1)

This directory stores owner-supplied agricultural knowledge sources and derived Phase 1 RAG artifacts.

## Folder Layout
- `documents/`: Original PDF documents supplied by the project owner. Original files are never overwritten.
- `processed/`: Optional intermediate extraction / chunk manifests for inspection.
- `vector_store/`: Persistent FAISS CPU index (`index.faiss`), synchronized chunk metadata (`chunks_metadata.json`), and document registry (`documents_registry.json`).
- `model_cache/`: Local cache for the Sentence Transformers multilingual embedding model (`intfloat/multilingual-e5-small`).

## Data Provenance & Safety Rules
- Only ingest verified, owner-supplied agricultural PDFs (extension publications, KVK manuals, university guides).
- Scanned/image-only PDFs without extractable text are flagged as `needs_ocr` and are not silently indexed as empty documents.
- Retrieved chunks are reference passages only and are not treated as automatically verified treatment instructions.
