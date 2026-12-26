# BioCLIP Plant Identification Evaluation Dataset

This directory holds **95 verified real plant photographs** collected on **2026-12-23** from public research and open-licensed repositories to evaluate **KrishiMitra AI's** BioCLIP plant species identification model and calibrate uncertainty thresholds.

---

## 1. Collected Dataset Summary (As of 2026-12-23)

| Folder | Common Name | Scientific Scope | Image Count | Suitability for `--plant-part whole_plant` |
| :--- | :--- | :--- | :---: | :--- |
| `Tomato/` | Tomato | *Solanum lycopersicum* | 12 | Whole tomato plants, garden vines, and plants with attached yellow flowers/tomatoes (no detached diseased leaves) |
| `Papaya/` | Papaya | *Carica papaya* | 12 | Whole papaya trees/crowns and living plant sections (note: `papaya_14.jpg` is a trunk-flower close-up; `papaya_13.jpg` is upper foliage) |
| `Okra/` | Okra (*Bhindi*) | *Abelmoschus esculentus* | 12 | Whole okra plants and living branches showing lobed leaves, hibiscus-like blossoms, and pods |
| `Neem/` | Neem | *Azadirachta indica* | 12 | Whole neem trees, canopies, compound leaf sprays, flowers, and fruits |
| `Chilli/` | Chilli (*Mirchi*) | *Capsicum annuum* & *Capsicum frutescens* | 11 | Whole chilli plants and fruiting branches (no bell/sweet peppers included) |
| `Rice/` | Rice (*Paddy*) | *Oryza sativa* | 12 | Flooded paddy fields, rice clumps, and attached panicles |
| `Wheat/` | Wheat | *Triticum aestivum* | 12 | Wheat field stands, tillers, and attached grain spikes |
| `out_of_catalog/` | Out-of-Catalog Plants | Non-catalog species (*Hibiscus rosa-sinensis*, *Bougainvillea spectabilis*, *Tagetes erecta*, *Aloe vera*, *Catharanthus roseus*) | 12 | Genuine non-catalog plants outside the 32-species crop catalog |

Total images: **95** (all verified with Pillow, SHA-256 deduplicated, minimum resolution `>= 224×224` px).

---

## 2. Datasets Used, Sources & Licenses

All source URLs, page URLs, and per-image licenses are documented row-by-row in [`dataset_sources.csv`](./dataset_sources.csv):

1. **iNaturalist Research-Grade Open Dataset** (`https://api.inaturalist.org/v1/observations`, `quality_grade=research`)
   - Human-curated, community-verified biodiversity observations with species-level consensus.
   - Licenses used: `CC0`, `CC-BY`, `CC-BY-SA`.
2. **Wikimedia Commons** (`https://commons.wikimedia.org/w/api.php`)
   - Public-domain and Creative Commons agricultural/botanical photographs (`CC0`, `CC BY`, `CC BY-SA`, `Public domain`).

*(Note: PlantVillage and PlantDoc were evaluated as candidate sources but excluded for `--plant-part whole_plant` evaluation because they consist primarily of single-leaf close-ups and diseased leaf pathology images.)*

---

## 3. Supported Image Formats & Validation Rules

- Supported extensions: `.jpg`, `.jpeg`, `.png`, `.webp`
- Minimum resolution enforced by backend: `64 × 64` px (collected images are `>= 224 × 224` px)
- Maximum file size: `10 MB`
- No AI-generated, synthetic, collage, or duplicate images are permitted.

---

## 4. Known Limitations

- **Mixed framing:** While whole-plant and field photographs were prioritized, a few records (particularly in `Okra/`, `Papaya/`, and `Chilli/`) emphasize flowering/fruiting branches attached to the living plant rather than distant full-field views.
- **Chilli species split:** Because *Capsicum annuum* records often mix sweet bell peppers with hot chillies, `Chilli/` combines explicitly labeled chilli photos from Wikimedia Commons with iNaturalist Research-Grade *Capsicum frutescens* (hot/bird's-eye chilli) observations.
- **Sample size:** `11–12` images per category is suitable for an initial baseline check; larger regional Indian field photo sets are recommended before locking production thresholds.
- **License attribution:** When redistributing `CC-BY` or `CC-BY-SA` images, retain attribution via `source_page_url` and `license` in `dataset_sources.csv`.

---

## 5. Running the BioCLIP Evaluation

From `C:\Users\Admin\Desktop\KrishiMitra-AI\backend`:

```powershell
.\venv\Scripts\python.exe -m scripts.evaluate_bioclip --dataset-dir dataset\labeled_dataset --plant-part whole_plant --output-json evaluation_report.json
```
