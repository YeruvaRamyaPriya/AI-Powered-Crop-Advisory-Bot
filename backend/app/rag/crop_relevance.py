from dataclasses import dataclass
from functools import lru_cache
import re

from app.schemas.knowledge_schema import RetrievedKnowledgeChunk

# Canonical crop -> (English/scientific terms, Hindi Devanagari stems, Telugu script stems)
# English terms use word-boundary matching; Indic stems allow inflectional suffixes cleanly.
MULTILINGUAL_CROP_LEXICON: dict[str, dict[str, tuple[str, ...]]] = {
    "tomato": {
        "en": ("tomato", "tomatoes", "solanum lycopersicum"),
        "hi": ("टमाटर",),
        "te": ("టమాటా", "టమాట", "టొమాటో"),
    },
    "rice": {
        "en": ("rice", "paddy", "oryza sativa"),
        "hi": ("धान", "चावल"),
        "te": ("వరి",),
    },
    "wheat": {
        "en": ("wheat", "triticum aestivum"),
        "hi": ("गेहूं", "गेहूँ"),
        "te": ("గోధుమ",),
    },
    "maize": {
        "en": ("maize", "sweet corn", "zea mays"),
        "hi": ("मक्का", "भुट्टा"),
        "te": ("మొక్కజొన్న",),
    },
    "sorghum": {
        "en": ("sorghum", "jowar", "sorghum bicolor"),
        "hi": ("ज्वार",),
        "te": ("జొన్న",),
    },
    "pearl_millet": {
        "en": ("pearl millet", "bajra", "cenchrus americanus", "pennisetum glaucum"),
        "hi": ("बाजरा",),
        "te": ("సజ్జ",),
    },
    "finger_millet": {
        "en": ("finger millet", "ragi", "eleusine coracana"),
        "hi": ("रागी", "मडुआ"),
        "te": ("రాగి", "రాగులు"),
    },
    "potato": {
        "en": ("potato", "potatoes", "solanum tuberosum"),
        "hi": ("आलू",),
        "te": ("బంగాళదుంప", "ఆలూగడ్డ"),
    },
    "chilli": {
        "en": ("chilli", "chillies", "chili pepper", "hot pepper", "mirchi", "capsicum", "bell pepper", "capsicum annuum"),
        "hi": ("मिर्ची", "शिमला मिर्च"),
        "te": ("మిరప", "మిర్చి", "సిమ్లా మిర్చి"),
    },
    "brinjal": {
        "en": ("brinjal", "eggplant", "aubergine", "solanum melongena"),
        "hi": ("बैंगन",),
        "te": ("వంకాయ", "వంగ"),
    },
    "okra": {
        "en": ("okra", "lady's finger", "ladys finger", "bhindi", "abelmoschus esculentus"),
        "hi": ("भिंडी", "भिन्डी"),
        "te": ("బెండ",),
    },
    "onion": {
        "en": ("onion", "onions", "allium cepa"),
        "hi": ("प्याज", "प्याज़"),
        "te": ("ఉల్లి",),
    },
    "garlic": {
        "en": ("garlic", "allium sativum"),
        "hi": ("लहसुन",),
        "te": ("వెల్లుల్లి",),
    },
    "cabbage": {
        "en": ("cabbage", "brassica oleracea var. capitata"),
        "hi": ("पत्तागोभी", "पत्ता गोभी"),
        "te": ("క్యాబేజీ",),
    },
    "cauliflower": {
        "en": ("cauliflower", "brassica oleracea var. botrytis"),
        "hi": ("फूलगोभी", "फूल गोभी"),
        "te": ("కాలీఫ్లవర్",),
    },
    "chickpea": {
        "en": ("chickpea", "bengal gram", "chana", "cicer arietinum"),
        "hi": ("चना",),
        "te": ("శనగ",),
    },
    "pigeon_pea": {
        "en": ("pigeon pea", "red gram", "redgram", "arhar", "tur dal", "cajanus cajan"),
        "hi": ("अरहर", "तूर"),
        "te": ("కంది",),
    },
    "green_gram": {
        "en": ("green gram", "greengram", "mung bean", "moong", "vigna radiata"),
        "hi": ("मूंग", "मूँग"),
        "te": ("పెసర",),
    },
    "black_gram": {
        "en": ("black gram", "blackgram", "urad", "urd", "vigna mungo"),
        "hi": ("उड़द",),
        "te": ("మినుము", "మినుములు"),
    },
    "groundnut": {
        "en": ("groundnut", "peanut", "peanuts", "arachis hypogaea"),
        "hi": ("मूंगफली", "मूँगफली"),
        "te": ("వేరుశనగ", "వేరుశెనగ"),
    },
    "cotton": {
        "en": ("cotton", "kapas", "gossypium"),
        "hi": ("कपास",),
        "te": ("పత్తి",),
    },
    "sugarcane": {
        "en": ("sugarcane", "sugar cane", "saccharum officinarum"),
        "hi": ("गन्ना",),
        "te": ("చెరకు",),
    },
    "tobacco": {
        "en": ("tobacco", "nicotiana tabacum"),
        "hi": ("तंबाकू", "तम्बाकू"),
        "te": ("పొగాకు",),
    },
    "mustard": {
        "en": ("mustard", "rapeseed", "sarson", "toria", "brassica juncea"),
        "hi": ("सरसों", "राई"),
        "te": ("ఆవాలు",),
    },
    "sunflower": {
        "en": ("sunflower", "helianthus annuus"),
        "hi": ("सूरजमुखी",),
        "te": ("పొద్దుతిరుగుడు",),
    },
    "mango": {
        "en": ("mango", "mangoes", "mangifera indica"),
        "hi": ("आम",),
        "te": ("మామిడి",),
    },
    "banana": {
        "en": ("banana", "bananas", "plantain", "musa acuminata"),
        "hi": ("केला", "केले"),
        "te": ("అరటి",),
    },
    "papaya": {
        "en": ("papaya", "pawpaw", "carica papaya"),
        "hi": ("पपीता",),
        "te": ("బొప్పాయి",),
    },
    "guava": {
        "en": ("guava", "psidium guajava"),
        "hi": ("अमरूद",),
        "te": ("జామ",),
    },
    "citrus": {
        "en": ("citrus", "lemon", "lime", "sweet orange", "citrus limon", "citrus sinensis"),
        "hi": ("नींबू", "नीबू", "संतरा", "मौसंबी"),
        "te": ("నిమ్మ", "బత్తాయి",),
    },
    "neem": {
        "en": ("neem", "azadirachta indica"),
        "hi": ("नीम",),
        "te": ("వేప",),
    },
    "tulsi": {
        "en": ("tulsi", "holy basil", "ocimum tenuiflorum", "ocimum sanctum"),
        "hi": ("तुलसी",),
        "te": ("తులసి",),
    },
    "curry_leaf": {
        "en": ("curry leaf", "curry leaves", "murraya koenigii"),
        "hi": ("कड़ी पत्ता", "मीठा नीम"),
        "te": ("కరివేపాకు",),
    },
    "coconut": {
        "en": ("coconut", "cocos nucifera"),
        "hi": ("नारियल",),
        "te": ("కొబ్బరి",),
    },
    "saffron": {
        "en": ("saffron", "crocus sativus", "kesar"),
        "hi": ("केसर",),
        "te": ("కుంకుమపువ్వు", "కుంకుమ పువ్వు"),
    },
    "cardamom": {
        "en": ("cardamom", "elettaria cardamomum", "elaichi"),
        "hi": ("इलायची",),
        "te": ("యాలకులు", "ఏలకులు"),
    },
    "turmeric": {
        "en": ("turmeric", "curcuma longa", "haldi"),
        "hi": ("हल्दी",),
        "te": ("పసుపు",),
    },
    "ginger": {
        "en": ("ginger", "zingiber officinale"),
        "hi": ("अदरक",),
        "te": ("అల్లం",),
    },
    "black_pepper": {
        "en": ("black pepper", "piper nigrum"),
        "hi": ("काली मिर्च",),
        "te": ("మిరియాలు",),
    },
    "soybean": {
        "en": ("soybean", "soyabean", "soya bean", "glycine max"),
        "hi": ("सोयाबीन",),
        "te": ("సోయాబీన్",),
    },
    "apple": {
        "en": ("malus domestica",),
        "hi": ("सेब",),
        "te": ("ఆపిల్",),
    },
    "grapes": {
        "en": ("grape", "grapes", "vitis vinifera"),
        "hi": ("अंगूर",),
        "te": ("ద్రాక్ష",),
    },
    "pomegranate": {
        "en": ("pomegranate", "punica granatum", "anar"),
        "hi": ("अनार",),
        "te": ("దానిమ్మ",),
    },
    "cucumber": {
        "en": ("cucumber", "cucumis sativus"),
        "hi": ("खीरा",),
        "te": ("దోస", "దోసకాయ"),
    },
    "tea": {
        "en": ("tea", "tea plantation", "tea crop", "tea plants", "camellia sinensis"),
        "hi": ("चाय",),
        "te": ("తేయాకు",),
    },
    "coffee": {
        "en": ("coffee", "coffea arabica", "coffea canephora"),
        "hi": ("कॉफी", "कॉफ़ी"),
        "te": ("కాఫీ",),
    },
    "barley": {
        "en": ("barley", "hordeum vulgare"),
        "hi": ("जौ",),
        "te": ("బార్లీ",),
    },
    "sesame": {
        "en": ("sesame", "sesamum indicum", "gingelly"),
        "hi": ("तिल",),
        "te": ("నువ్వులు",),
    },
    "coriander": {
        "en": ("coriander", "coriandrum sativum", "dhania"),
        "hi": ("धनिया",),
        "te": ("కొత్తిమీర", "ధనియాలు"),
    },
    "cumin": {
        "en": ("cumin", "cuminum cyminum", "jeera"),
        "hi": ("जीरा",),
        "te": ("జీలకర్ర",),
    },
    "watermelon": {
        "en": ("watermelon", "citrullus lanatus"),
        "hi": ("तरबूज",),
        "te": ("పుచ్చకాయ",),
    },
    "amla": {
        "en": ("amla", "indian gooseberry", "emblica officinalis", "phyllanthus emblica"),
        "hi": ("आंवला", "आँवला"),
        "te": ("ఉసిరి",),
    },
    "apricot": {
        "en": ("apricot", "apricots", "prunus armeniaca"),
        "hi": ("खूबानी", "खुबानी"),
        "te": ("ఆప్రికాట్",),
    },
    "arecanut": {
        "en": ("arecanut", "areca nut", "betel nut", "areca catechu"),
        "hi": ("सुपारी",),
        "te": ("పోక", "వక్క"),
    },
    "ber": {
        "en": ("ber", "indian jujube", "ziziphus mauritiana"),
        "hi": ("बेर",),
        "te": ("రేగు",),
    },
    "betelvine": {
        "en": ("betelvine", "betel vine", "piper betle"),
        "hi": ("पान",),
        "te": ("తమలపాకు",),
    },
    "broccoli": {
        "en": ("broccoli", "brassica oleracea var. italica"),
        "hi": ("ब्रोकली",),
        "te": ("బ్రోకలీ",),
    },
    "cashew": {
        "en": ("cashew", "cashew nut", "anacardium occidentale"),
        "hi": ("काजू",),
        "te": ("జీడిమామిడి",),
    },
    "castor": {
        "en": ("castor", "castor bean", "ricinus communis"),
        "hi": ("अरंडी", "अरण्डी"),
        "te": ("ఆముదం",),
    },
    "cherry": {
        "en": ("cherry", "cherries", "prunus avium"),
        "hi": ("चेरी",),
        "te": ("చెర్రీ",),
    },
    "clove": {
        "en": ("clove", "cloves", "syzygium aromaticum"),
        "hi": ("लौंग",),
        "te": ("లవంగం", "లవంగాలు"),
    },
    "cucurbit": {
        "en": (
            "cucurbitaceous",
            "cucurbitaceous vegetable",
            "cucurbit",
            "cucurbits",
            "bitter gourd",
            "bottle gourd",
            "ridge gourd",
            "sponge gourd",
            "pumpkin",
        ),
        "hi": ("कद्दूवर्गीय", "लौकी", "करेला", "तोरी", "कद्दू"),
        "te": ("తీగజాతి", "సొరకాయ", "కాకర", "బీర"),
    },
    "custard_apple": {
        "en": ("custard apple", "sitaphal", "annona squamosa"),
        "hi": ("सीताफल", "शरीफा"),
        "te": ("సీతాఫలం",),
    },
    "drumstick": {
        "en": ("drumstick", "moringa", "moringa oleifera"),
        "hi": ("सहजन", "मुनगा"),
        "te": ("మునగ",),
    },
    "fennel": {
        "en": ("fennel", "saunf", "foeniculum vulgare"),
        "hi": ("सौंफ",),
        "te": ("సోంపు",),
    },
    "fenugreek": {
        "en": ("fenugreek", "methi", "trigonella foenum-graecum"),
        "hi": ("मेथी",),
        "te": ("మెంతి", "మెంతులు"),
    },
    "fig": {
        "en": ("figs", "ficus carica"),
        "hi": ("अंजीर",),
        "te": ("అత్తి",),
    },
    "horse_gram": {
        "en": ("horse gram", "horsegram", "macrotyloma uniflorum"),
        "hi": ("कुलथी",),
        "te": ("ఉలవలు",),
    },
    "jackfruit": {
        "en": ("jackfruit", "artocarpus heterophyllus"),
        "hi": ("कटहल",),
        "te": ("పనస",),
    },
    "kiwi": {
        "en": ("kiwi", "kiwifruit", "actinidia deliciosa"),
        "hi": ("कीवी",),
        "te": ("కివి",),
    },
    "lablab_bean": {
        "en": ("lablab bean", "lablabbean", "lablab", "hyacinth bean", "lablab purpureus"),
        "hi": ("सेम",),
        "te": ("చిక్కుడు",),
    },
    "leguminous_vegetables": {
        "en": ("leguminous vegetables", "leguminous", "french bean", "cluster bean"),
        "hi": ("फलीदार सब्जियां", "ग्वारफली"),
        "te": ("గోరుచిక్కుడు",),
    },
    "lentil": {
        "en": ("lentil", "lentils", "masoor", "lens culinaris"),
        "hi": ("मसूर",),
        "te": ("మసూర్",),
    },
    "litchi": {
        "en": ("litchi", "lychee", "litchi chinensis"),
        "hi": ("लीची",),
        "te": ("లిచ్చి",),
    },
    "loquat": {
        "en": ("loquat", "eriobotrya japonica"),
        "hi": ("लोकाट",),
        "te": ("లోక్వాట్",),
    },
    "mint": {
        "en": ("mint", "mentha", "peppermint", "spearmint", "mentha arvensis"),
        "hi": ("पुदीना",),
        "te": ("పుదీనా",),
    },
    "moth_bean": {
        "en": ("moth bean", "mothbean", "vigna aconitifolia"),
        "hi": ("मोठ",),
        "te": ("మోత్ బీన్",),
    },
    "oil_palm": {
        "en": ("oil palm", "oilpalm", "elaeis guineensis"),
        "hi": ("ऑयल पाम", "ताड़ का तेल"),
        "te": ("ఆయిల్ పామ్",),
    },
    "passion_fruit": {
        "en": ("passion fruit", "passionfruit", "passiflora edulis"),
        "hi": ("पैशन फ्रूट",),
        "te": ("ప్యాషన్ ఫ్రూట్",),
    },
    "pea": {
        "en": ("green pea", "garden pea", "field pea", "peas"),
        "hi": ("मटर",),
        "te": ("బఠానీ", "బఠాణీ"),
    },
    "peach": {
        "en": ("peach", "peaches", "prunus persica"),
        "hi": ("आड़ू",),
        "te": ("పీచ్",),
    },
    "pear": {
        "en": ("pear", "pears", "pyrus communis"),
        "hi": ("नाशपाती",),
        "te": ("బేరి",),
    },
    "persimmon": {
        "en": ("persimmon", "diospyros kaki"),
        "hi": ("तेंदू", "परसिमन"),
        "te": ("పెర్సిమన్",),
    },
    "phalsa": {
        "en": ("phalsa", "falsa", "grewia asiatica"),
        "hi": ("फालसा",),
        "te": ("ఫాల్సా",),
    },
    "pineapple": {
        "en": ("pineapple", "pineapples", "ananas comosus"),
        "hi": ("अनानास",),
        "te": ("అనాస",),
    },
    "rajmah": {
        "en": ("rajmah", "rajma", "kidney bean", "phaseolus vulgaris"),
        "hi": ("राजमा",),
        "te": ("రాజ్మా",),
    },
    "raspberry": {
        "en": ("raspberry", "raspberries", "rubus idaeus"),
        "hi": ("रसभरी",),
        "te": ("రాస్ప్బెర్రీ",),
    },
    "safflower": {
        "en": ("safflower", "carthamus tinctorius"),
        "hi": ("कुसुम",),
        "te": ("కుసుమ", "కుసుమలు"),
    },
    "sapota": {
        "en": ("sapota", "chikoo", "sapodilla", "manilkara zapota"),
        "hi": ("चीकू", "सपोटा"),
        "te": ("సపోటా",),
    },
    "spinach": {
        "en": ("spinach", "palak", "spinacia oleracea"),
        "hi": ("पालक",),
        "te": ("పాలకూర",),
    },
    "strawberry": {
        "en": ("strawberry", "strawberries", "fragaria"),
        "hi": ("स्ट्रॉबेरी",),
        "te": ("స్ట్రాబెర్రీ",),
    },
    "tapioca": {
        "en": ("tapioca", "cassava", "manihot esculenta"),
        "hi": ("टैपिओका", "कसावा"),
        "te": ("కర్రపెండలం", "టపియోకా"),
    },
    "walnut": {
        "en": ("walnut", "walnuts", "juglans regia"),
        "hi": ("अखरोट",),
        "te": ("అక్రోట్",),
    },
    "quinoa": {
        "en": ("quinoa", "chenopodium quinoa"),
        "hi": ("क्विनोआ",),
        "te": ("క్వినోవా",),
    },
    "oats": {
        "en": ("oats", "oat", "avena sativa"),
        "hi": ("जई",),
        "te": ("ఓట్స్",),
    },
    "tea_leaf_generic": {
        # Keep separate strict phrase fallback if someone simply says "tea cultivation"
        "en": ("tea cultivation", "tea bushes", "tea pests"),
        "hi": (),
        "te": (),
    },
}

# Normalize aliases like tea_leaf_generic -> tea cleanly
_CANONICAL_REMAP = {
    "tea_leaf_generic": "tea",
}


def _compile_crop_patterns() -> dict[str, list[re.Pattern[str]]]:
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for crop_key, langs in MULTILINGUAL_CROP_LEXICON.items():
        canon = _CANONICAL_REMAP.get(crop_key, crop_key)
        bucket = compiled.setdefault(canon, [])
        for term in langs.get("en", ()):
            bucket.append(re.compile(rf"\b{re.escape(term)}\b", flags=re.IGNORECASE))
        for term in langs.get("hi", ()):
            bucket.append(re.compile(rf"(?<![\u0900-\u097F]){re.escape(term)}"))
        for term in langs.get("te", ()):
            bucket.append(re.compile(rf"(?<![\u0C00-\u0C7F]){re.escape(term)}"))

    # Special fixed-width negative lookbehinds so compound pulse crops never falsely match pea,
    # and figure labels like "Fig. 1" never falsely match the fruit crop Fig.
    compiled.setdefault("pea", []).append(
        re.compile(r"(?<!pigeon )(?<!chick )\bpea\b", flags=re.IGNORECASE)
    )
    compiled.setdefault("apple", []).append(
        re.compile(r"(?<!custard )\bapples?\b", flags=re.IGNORECASE)
    )
    compiled.setdefault("chilli", []).append(
        re.compile(r"(?<!काली )(?<![\u0900-\u097F])मिर्च")
    )
    compiled.setdefault("fig", []).append(
        re.compile(r"\bfig\b(?!\.\s*\d)", flags=re.IGNORECASE)
    )
    return compiled


_CROP_PATTERNS = _compile_crop_patterns()


@dataclass(frozen=True)
class CropValidationOutcome:
    query_crops: tuple[str, ...]
    matched_chunks: list[RetrievedKnowledgeChunk]
    rejected_for_crop_mismatch_count: int
    crop_validation_status: str  # "no_crop_specified" | "matched" | "crop_mismatch"


def detect_crops_in_text(text: str) -> set[str]:
    """Deterministically detect canonical crop names mentioned in English, Hindi, or Telugu text."""
    raw = (text or "").strip()
    if not raw:
        return set()
    found: set[str] = set()
    for canon_crop, patterns in _CROP_PATTERNS.items():
        if any(pat.search(raw) for pat in patterns):
            found.add(canon_crop)
    return found


@lru_cache(maxsize=1024)
def detect_document_title_crops(document_title: str, document_name: str) -> frozenset[str]:
    """Cached canonical crop detection for document title + filename headers."""
    title_and_file = f"{document_title or ''} {(document_name or '').replace('_', ' ')}"
    return frozenset(detect_crops_in_text(title_and_file))


def is_chunk_relevant_to_crops(
    chunk: RetrievedKnowledgeChunk,
    query_crops: set[str],
) -> bool:
    """
    Verify whether a retrieved chunk is genuinely relevant to at least one queried crop.
    - If document title/filename declares primary subject crop(s), require overlap with query_crops
      (preventing incidental trap/pest mentions in a single-crop manual from validating unrelated crops).
    - If document title is generic/multi-crop (no single crop in title), require chunk text itself
      to mention one of the query crops.
    """
    if not query_crops:
        return True

    doc_title_crops = detect_document_title_crops(chunk.document_title, chunk.document_name)
    if doc_title_crops:
        return bool(doc_title_crops & query_crops)

    chunk_text_crops = detect_crops_in_text(chunk.chunk_text)
    return bool(chunk_text_crops & query_crops)


def validate_chunks_for_query_crops(
    query: str,
    chunks: list[RetrievedKnowledgeChunk],
) -> CropValidationOutcome:
    """
    Validate retrieved passages against any explicit crop(s) mentioned in the farmer's query.
    General agricultural questions without explicit crop names pass without restriction.
    """
    query_crops = detect_crops_in_text(query)
    if not query_crops:
        return CropValidationOutcome(
            query_crops=(),
            matched_chunks=list(chunks),
            rejected_for_crop_mismatch_count=0,
            crop_validation_status="no_crop_specified",
        )

    matched = [c for c in chunks if is_chunk_relevant_to_crops(c, query_crops)]
    rejected = len(chunks) - len(matched)
    status = "matched" if matched else "crop_mismatch"
    return CropValidationOutcome(
        query_crops=tuple(sorted(query_crops)),
        matched_chunks=matched,
        rejected_for_crop_mismatch_count=rejected,
        crop_validation_status=status,
    )
