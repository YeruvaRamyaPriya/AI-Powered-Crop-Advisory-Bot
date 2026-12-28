import json
import logging
import os
import re
from typing import Literal, Optional

from fastapi import UploadFile

from app.ai_models.disease_classifier import (
    BaseDiseaseClassifier,
    DiseaseModelNotReadyError,
    TorchvisionDiseaseClassifier,
    UnsupportedCropForDiseaseError,
)
from app.rag.crop_relevance import validate_chunks_for_query_crops
from app.rag.retrieval_service import KnowledgeRetrievalService
from app.runtime_config import is_low_memory_mode
from app.schemas.chat_schema import ChatSourceCitation
from app.schemas.disease_schema import (
    DiseaseCandidate,
    DiseaseDetectResponse,
    DiseaseGuidanceSummary,
    StructuredDiseaseGuidance,
    SupportedCropsResponse,
    WeatherSnapshot,
    ZeroShotSymptomCue,
)
from app.schemas.knowledge_schema import RetrievedKnowledgeChunk
from app.schemas.plant_schema import PlantIdentificationResponse, PlantPartHint
from app.services.groq_service import GroqChatService, GroqServiceError, _build_sources
from app.services.image_validation_service import validate_and_preprocess_image
from app.services.plant_identification_service import PlantIdentificationService
from app.services.weather_service import WeatherService

logger = logging.getLogger(__name__)

DEFAULT_DISEASE_CONFIDENCE_THRESHOLD = float(os.getenv("DISEASE_CONFIDENCE_THRESHOLD", "0.60"))
DEFAULT_DISEASE_MIN_MARGIN = float(os.getenv("DISEASE_MIN_MARGIN", "0.15"))

UNCERTAIN_DISEASE_GUIDANCE = (
    "Disease prediction is uncertain under the configured confidence and margin thresholds. "
    "Do NOT treat this result as a confirmed disease diagnosis or apply chemical sprays based on "
    "this image alone. Please capture a sharp, well-lit close-up of the symptomatic leaf or consult "
    "your local Krishi Vigyan Kendra (KVK) or agricultural extension officer."
)

LANGUAGE_PROMPTS = {
    "en": "Respond entirely in clear, simple farmer-friendly English (preserving Latin scientific disease names and verified product names accurately).",
    "hi": "Respond entirely in clear, simple farmer-friendly Hindi using Devanagari script (preserving Latin scientific names and verified product names in parentheses cleanly).",
    "te": "Respond entirely in clear, simple farmer-friendly Telugu using Telugu script (preserving Latin scientific names and verified product names in parentheses cleanly).",
}

_SECTION_LABELS = {
    "en": (
        "1. Crop Name",
        "2. Observed Symptoms",
        "3. Possible Disease or Problem",
        "4. Possible Contributing Factors",
        "5. Weather-Related Observations",
        "6. Preventive Measures",
        "7. Recommended Next Steps",
        "8. Expert Consultation Advice",
    ),
    "hi": (
        "1. फसल का नाम",
        "2. देखे गए लक्षण",
        "3. संभावित रोग या समस्या",
        "4. संभावित सहायक कारक",
        "5. मौसम संबंधी अवलोकन",
        "6. रोकथाम के उपाय",
        "7. अनुशंसित अगले कदम",
        "8. विशेषज्ञ परामर्श सलाह",
    ),
    "te": (
        "1. పంట పేరు",
        "2. గమనించిన లక్షణాలు",
        "3. సంభావ్య తెగులు లేదా సమస్య",
        "4. దోహదపడే సంభావ్య కారకాలు",
        "5. వాతావరణ సంబంధిత పరిశీలనలు",
        "6. నివారణ చర్యలు",
        "7. తదుపరి సూచించిన చర్యలు",
        "8. నిపుణుల సలహా",
    ),
}


def _clean_condition_name(disease_name: Optional[str]) -> str:
    if not disease_name:
        return ""
    return (
        disease_name.replace("(Pest)", "")
        .replace("(Nutritional)", "")
        .replace("(Abiotic)", "")
        .strip()
    )


def _prioritize_disease_chunks(
    chunks: list[RetrievedKnowledgeChunk],
    disease_name: Optional[str],
    limit: int = 4,
) -> list[RetrievedKnowledgeChunk]:
    """Boost chunks that explicitly mention predicted condition tokens without relaxing crop gating."""
    if not chunks:
        return []
    clean = _clean_condition_name(disease_name).lower()
    tokens = [
        t
        for t in re.findall(r"[a-z]{3,}", clean)
        if t not in {"leaf", "spot", "virus", "disease", "stress"}
    ]
    if not tokens:
        return chunks[:limit]

    def _score(ch: RetrievedKnowledgeChunk) -> tuple[int, float]:
        txt = ch.chunk_text.lower()
        phrase_hit = 1 if clean and clean in txt else 0
        token_hits = sum(1 for tok in tokens if tok in txt)
        return (phrase_hit * 10 + token_hits, ch.ranking_score or ch.similarity_score)

    return sorted(chunks, key=_score, reverse=True)[:limit]


def _chunks_mention_weather_factors(chunks: list[RetrievedKnowledgeChunk]) -> bool:
    """Only allow disease-weather correlation notes when retrieved manuals mention weather/moisture cues."""
    if not chunks:
        return False
    combined = " ".join(c.chunk_text.lower() for c in chunks)
    weather_cues = ("humid", "moisture", "rain", "wet", "temperature", "dew", "waterlog", "drainage")
    return any(cue in combined for cue in weather_cues)


def _tier_label(tier: str, language: Literal["en", "hi", "te"]) -> str:
    if language == "hi":
        return {"supported": "समर्थित (Supported)", "experimental": "प्रायोगिक (Experimental — सावधानी आवश्यक)", "unsupported": "असमर्थित (Unsupported)"}.get(tier, tier)
    if language == "te":
        return {"supported": "మద్దతు ఉంది (Supported)", "experimental": "ప్రయోగాత్మక (Experimental — KVK ధృవీకరణ అవసరం)", "unsupported": "మద్దతు లేదు (Unsupported)"}.get(tier, tier)
    return {"supported": "Supported", "experimental": "Experimental (stricter uncertainty gates)", "unsupported": "Unsupported"}.get(tier, tier)


def _build_section_1_crop_name(
    crop_name: str,
    support_tier: str,
    plant_result: PlantIdentificationResponse,
    language: Literal["en", "hi", "te"],
    crop_identification_source: Literal["bioclip", "farmer_confirmed"] = "bioclip",
) -> str:
    top_cand = plant_result.predicted_plant
    conf_pct = f"{round(float(top_cand.confidence) * 100, 1)}%" if top_cand else "N/A"
    raw_sim = f"{top_cand.similarity_score:.3f}" if (top_cand and top_cand.similarity_score is not None) else "N/A"
    sci = f" ({top_cand.scientific_name})" if (top_cand and top_cand.scientific_name) else ""
    tier_txt = _tier_label(support_tier, language)

    if crop_identification_source == "farmer_confirmed":
        if language == "hi":
            return (
                f"किसान द्वारा पुष्ट फसल: {crop_name} | सहायता स्तर: {tier_txt} "
                f"(नोट: BioCLIP स्वचालित पहचान अनिश्चित थी; यह परिणाम किसान द्वारा चुनी गई फसल पर आधारित प्रारंभिक जांच है, AI द्वारा प्रजाति पुष्टि नहीं)।"
            )
        if language == "te":
            return (
                f"రైతు నిర్ధారించిన పంట: {crop_name} | మద్దతు స్థాయి: {tier_txt} "
                f"(గమనిక: BioCLIP స్వయంచాలక గుర్తింపు అనిశ్చితంగా ఉంది; ఇది మీరు ఎంచుకున్న పంట ఆధారిత ప్రాథమిక స్క్రీనింగ్ మాత్రమే, AI జాతి నిర్ధారణ కాదు)."
            )
        return (
            f"Farmer-confirmed crop: {crop_name} | Support tier: {tier_txt} "
            f"(Note: BioCLIP visual species check was uncertain [top score: {conf_pct}, raw: {raw_sim}]; "
            f"Stage-2 screening ran on your selected crop and is NOT AI species-verified)."
        )

    if language == "hi":
        return (
            f"पहचानी गई फसल: {crop_name}{sci} | BioCLIP सापेक्ष स्कोर: {conf_pct} "
            f"(कच्ची समानता: {raw_sim}) | समर्थन स्तर: {tier_txt}।"
        )
    if language == "te":
        return (
            f"గుర్తించిన పంట: {crop_name}{sci} | BioCLIP సాపేక్ష స్కోరు: {conf_pct} "
            f"(రా సిమిలారిటీ: {raw_sim}) | పంట మద్దతు స్థాయి: {tier_txt}."
        )
    return (
        f"Identified crop: {crop_name}{sci} | BioCLIP relative score: {conf_pct} "
        f"(raw similarity: {raw_sim}) | Support tier: {tier_txt}."
    )


def _build_section_3_possible_disease(
    crop_name: str,
    status: str,
    top: Optional[DiseaseCandidate],
    alternatives: list[DiseaseCandidate],
    margin: Optional[float],
    is_ood: bool,
    uncertainty_reasons: list[str],
    language: Literal["en", "hi", "te"],
    symptom_cues: list[ZeroShotSymptomCue] | None = None,
    observed_symptoms: Optional[str] = None,
) -> str:
    alt_str = ", ".join(f"{c.disease_name} ({c.confidence * 100:.1f}%)" for c in alternatives) if alternatives else "None"
    conf_pct = f"{top.confidence * 100:.1f}%" if top else "N/A"
    margin_pct = f"{margin * 100:.1f}%" if margin is not None else "N/A"

    if status == "unsupported_crop":
        cue_str = ", ".join(
            f"{c.label} (sim {c.similarity:.3f})" for c in (symptom_cues or [])[:2]
        )
        obs_str = f" Reported symptoms: {observed_symptoms}." if observed_symptoms else ""
        if language == "hi":
            base = f"{crop_name} के लिए प्रशिक्षित रोग वर्गीकरण मॉडल नहीं है; BioCLIP ज़ीरो-शॉट दृश्य जांच + NIPHM सलाह (Advisory Mode) का उपयोग किया गया।"
            if cue_str:
                base += f" संभावित दृश्य संकेत: {cue_str}।"
            return f"{base}{obs_str}"
        if language == "te":
            base = f"{crop_name} పంటకు శిక్షణ పొందిన రోగ మోడల్ లేదు; BioCLIP జీరో-షాట్ దృశ్య పరిశీలన + NIPHM సలహా (Advisory Mode) ఉపయోగించబడింది."
            if cue_str:
                base += f" గమనించిన దృశ్య సంకేతాలు: {cue_str}."
            return f"{base}{obs_str}"
        base = f"Zero-Shot Visual Screening + NIPHM Advisory for {crop_name} (no trained EfficientNet-B0 head; not a calibrated disease classification score)."
        if cue_str:
            base += f" Visual cues: {cue_str}."
        return f"{base}{obs_str}"

    if status == "healthy_detected" and top:
        if language == "hi":
            return f"पत्ती मुख्य रूप से 'स्वस्थ' ({top.disease_name}) वर्ग से मेल खाती है (विश्वास: {conf_pct}, अंतर: {margin_pct})। अन्य विकल्प: {alt_str}। यह केवल फोटो-आधारित प्रारंभिक जांच है।"
        if language == "te":
            return f"ఆకు ప్రధానంగా 'ఆరోగ్యకరమైన' ({top.disease_name}) తరగతికి సరిపోలింది (నమ్మకం: {conf_pct}, తేడా: {margin_pct}). ప్రత్యామ్నాయాలు: {alt_str}. ఇది ప్రాథమిక దృశ్య పరిశీలన మాత్రమే."
        return f"Leaf matches 'Healthy' ({top.disease_name}) visual class (calibrated confidence: {conf_pct}, margin: {margin_pct}; alternatives: {alt_str}). Visual screen only, not lab confirmation."

    if status == "uncertain_disease" and top:
        reasons_str = ", ".join(uncertainty_reasons) if uncertainty_reasons else "low confidence/margin"
        ood_flag = " [OOD Warning]" if is_ood else ""
        if language == "hi":
            return (
                f"अनिश्चित अनुमान (पुष्ट निदान नहीं){ood_flag}: शीर्ष संभावना '{top.disease_name}' "
                f"(विश्वास: {conf_pct}, अंतर: {margin_pct}; कारण: {reasons_str})। अन्य विकल्प: {alt_str}।"
            )
        if language == "te":
            return (
                f"అనిశ్చిత అంచనా (నిర్ధారించబడిన రోగనిర్ధారణ కాదు){ood_flag}: అగ్ర అవకాశం '{top.disease_name}' "
                f"(నమ్మకం: {conf_pct}, తేడా: {margin_pct}; కారణాలు: {reasons_str}). ప్రత్యామ్నాయాలు: {alt_str}."
            )
        return (
            f"Uncertain prediction — NOT a confirmed diagnosis{ood_flag}: top visual candidate is '{top.disease_name}' "
            f"(calibrated confidence: {conf_pct}, margin: {margin_pct}; triggered gates: {reasons_str}). "
            f"Alternatives: {alt_str}."
        )

    if top:
        if language == "hi":
            return f"संभावित रोग/समस्या: {top.disease_name} ({top.category_type}) | कैलिब्रेटेड विश्वास: {conf_pct} | अंतर: {margin_pct} | अन्य विकल्प: {alt_str}। (प्रयोगशाला पुष्टि आवश्यक है)"
        if language == "te":
            return f"సంభావ్య తెగులు/సమస్య: {top.disease_name} ({top.category_type}) | కాలిబ్రేటెడ్ నమ్మకం: {conf_pct} | తేడా: {margin_pct} | ప్రత్యామ్నాయాలు: {alt_str}. (ప్రయోగశాల నిర్ధారణ కాదు)"
        return f"Likely visual screening candidate: {top.disease_name} ({top.category_type}) | Calibrated confidence: {conf_pct} | Margin: {margin_pct} | Alternatives: {alt_str} (visual screen only, not lab-confirmed)."

    return "Disease status unavailable."


def _build_section_5_weather(
    weather: WeatherSnapshot,
    disease_name: Optional[str],
    status: str,
    chunks: list[RetrievedKnowledgeChunk],
    language: Literal["en", "hi", "te"],
) -> str:
    if not weather.available:
        if language == "hi":
            return "मौसम की जानकारी उपलब्ध नहीं है (Weather information unavailable)।"
        if language == "te":
            return "వాతావరణ సమాచారం అందుబాటులో లేదు (Weather information unavailable)."
        return "Weather information unavailable."

    loc = weather.location_name or "Selected location"
    t_str = f"{weather.temperature_c:.1f}°C" if weather.temperature_c is not None else "N/A"
    h_str = f"{weather.relative_humidity_pct:.0f}%" if weather.relative_humidity_pct is not None else "N/A"
    p_mm = weather.rain_mm if weather.rain_mm is not None else weather.precipitation_mm
    r_str = f"{p_mm:.1f} mm" if p_mm is not None else "0.0 mm"
    w_str = f"{weather.wind_speed_kmh:.1f} km/h" if weather.wind_speed_kmh is not None else "N/A"
    cond = weather.weather_condition or "Observed"
    can_link_weather = (status == "detected" and disease_name and _chunks_mention_weather_factors(chunks))
    humid_warm = (
        (weather.relative_humidity_pct is not None and weather.relative_humidity_pct >= 70.0)
        or (p_mm is not None and p_mm > 0.0)
    )

    forecast_extra = f" | {weather.forecast_summary}" if weather.forecast_summary else ""
    if language == "hi":
        base = f"स्थान: {loc} ({weather.source_provider}) | मौसम: {cond} | तापमान: {t_str} | आर्द्रता: {h_str} | वर्षा: {r_str} | हवा: {w_str}{forecast_extra}।"
        if can_link_weather:
            note = (
                f"वर्तमान नमी/तापमान ({h_str}, {t_str}) प्राप्त कृषि संदर्भों में वर्णित रोग-अनुकूल नमी स्थितियों के अनुरूप हो सकते हैं।"
                if humid_warm
                else f"प्राप्त संदर्भों के अनुसार पत्ती के रोग अक्सर उच्च आर्द्रता या वर्षा में बढ़ते हैं; वर्तमान रीडिंग {h_str} व {r_str} है।"
            )
            return f"{base} {note}"
        return base

    if language == "te":
        base = f"ప్రాంతం: {loc} ({weather.source_provider}) | స్థితి: {cond} | ఉష్ణోగ్రత: {t_str} | తేమ: {h_str} | వర్షపాతం: {r_str} | గాలి: {w_str}{forecast_extra}."
        if can_link_weather:
            note = (
                f"ప్రస్తుత తేమ మరియు ఉష్ణోగ్రత ({h_str}, {t_str}) NIPHM పత్రాలలో పేర్కొన్న తెగులు అనుకూల పరిస్థితులకు దగ్గరగా ఉండవచ్చు."
                if humid_warm
                else f"NIPHM ఆధారాల ప్రకారం అధిక తేమ లేదా వర్షం ఆకు తెగుళ్లను పెంచుతుంది; ప్రస్తుత నమోదు {h_str}, {r_str}."
            )
            return f"{base} {note}"
        return base

    base = f"Location: {loc} ({weather.source_provider}) | Condition: {cond} | Temperature: {t_str} | Humidity: {h_str} | Rainfall: {r_str} | Wind: {w_str}{forecast_extra}."
    if can_link_weather:
        note = (
            f"Observed moisture/temperature ({h_str} humidity, {t_str}) falls in the humid/moist range cited in retrieved manuals as potentially favoring foliar disease spread."
            if humid_warm
            else f"Retrieved manuals note moisture and favorable temperatures influence disease development; continue tracking field humidity ({h_str}) and rainfall ({r_str})."
        )
        return f"{base} {note}"
    return base


def _build_8_section_baseline(
    crop_name: str,
    support_tier: str,
    disease_name: Optional[str],
    status: str,
    kb_status: str,
    language: Literal["en", "hi", "te"],
    matched_chunks: list[RetrievedKnowledgeChunk],
    plant_result: PlantIdentificationResponse,
    top: Optional[DiseaseCandidate],
    alternatives: list[DiseaseCandidate],
    margin: Optional[float],
    is_ood: bool,
    uncertainty_reasons: list[str],
    weather: WeatherSnapshot,
    crop_identification_source: Literal["bioclip", "farmer_confirmed"] = "bioclip",
    symptom_cues: list[ZeroShotSymptomCue] | None = None,
    observed_symptoms: Optional[str] = None,
) -> StructuredDiseaseGuidance:
    s1 = _build_section_1_crop_name(
        crop_name,
        support_tier,
        plant_result,
        language,
        crop_identification_source=crop_identification_source,
    )
    s3 = _build_section_3_possible_disease(
        crop_name,
        status,
        top,
        alternatives,
        margin,
        is_ood,
        uncertainty_reasons,
        language,
        symptom_cues=symptom_cues,
        observed_symptoms=observed_symptoms,
    )
    s5 = _build_section_5_weather(weather, disease_name, status, matched_chunks, language)
    has_docs = kb_status == "grounded" and len(matched_chunks) > 0
    cond = disease_name or ("Healthy" if status == "healthy_detected" else "Uncertain")

    if language == "hi":
        s2 = (
            f"फोटो से की गई जांच: यह मॉडल केवल अपलोड की गई पत्ती/पौधे की बाहरी छवि देखता है और अदृश्य लक्षण (जैसे जड़ सड़न या तने के अंदर का संक्रमण) नहीं देख सकता।"
            + (
                f" प्राप्त NIPHM मैनुअल में {crop_name} ({cond}) के संदर्भित लक्षणों की तुलना खेत की पत्तियों के धब्बों, रंग परिवर्तन या कीट क्षति से करें।"
                if has_docs
                else " इस रोग के लिए पर्याप्त NIPHM लक्षण विवरण उपलब्ध नहीं हैं; खेत में दोनों ओर की पत्तियों की जांच करें।"
            )
        )
        s4 = (
            "प्राप्त कृषि दस्तावेज़ों के अनुसार संभावित सहायक कारकों में उच्च आर्द्रता, अनुकूल तापमान, पत्तियों पर नमी/जलभराव, सघन रोपण या पूर्व-संक्रमित अवशेष शामिल हो सकते हैं (यह पुष्ट कारण नहीं है)।"
            if has_docs
            else "सहायक कारकों के लिए पर्याप्त आधिकारिक प्रमाण प्राप्त नहीं हुए; नमी, जल निकासी और फसल अवशेषों की जांच करें।"
        )
        s6 = (
            "NIPHM अनुशंसित निवारक उपाय: खेत की स्वच्छता रखें, रोगग्रस्त अवशेष सुरक्षित नष्ट करें, उचित फसल दूरी व जल निकासी बनाए रखें, फसल चक्र अपनाएं और उपलब्ध होने पर प्रतिरोधी किस्मों का चयन करें।"
            if has_docs
            else "सामान्य रोकथाम (अप्रमाणित): साफ खेत रखें, जल निकासी सुधारें, प्रमाणित बीज चुनें और फसल चक्र अपनाएं।"
        )
        s7 = (
            "1. तुरंत कदम: प्रभावित पौधों को चिह्नित करें और स्वस्थ पौधों से उपकरणों का संपर्क बचाएं।\n"
            "2. प्रभावित पौधों का प्रबंधन: अत्यधिक संक्रमित पत्तियों को सुरक्षित रूप से हटाएं।\n"
            "3. आगामी निगरानी: अगले 3–5 दिनों तक नए धब्बों या फैलाव की जांच करें।\n"
            "4. सस्य एवं जैविक नियंत्रण: नीचे दिए गए NIPHM संदर्भों के अनुसार जैविक व सांस्कृतिक उपायों को प्राथमिकता दें।\n"
            "5. रासायनिक प्रबंधन: केवल तभी अपनाएं जब नीचे उद्धृत आधिकारिक NIPHM संदर्भों में स्पष्ट रूप से समर्थित हो; बिना KVK विशेषज्ञ पुष्टि के कोई रासायनिक छिड़काव या खुराक न अपनाएं।"
        )
        s8 = "कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से संपर्क कब करें: यदि पहचान अनिश्चित या प्रायोगिक (Experimental) है, लक्षण तेजी से फैल रहे हैं, या खेत की स्थिति भिन्न दिखती है। यह AI जांच प्रयोगशाला-पुष्ट निदान का विकल्प नहीं है।"
    elif language == "te":
        s2 = (
            f"ఫోటో దృశ్య పరిశీలన: ఈ AI వ్యవస్థ అప్‌లోడ్ చేసిన పైభాగ ఫోటోను మాత్రమే పరిశీలిస్తుంది; వేర్లు లేదా కాండం లోపలి కనిపించని లక్షణాలను గుర్తించలేదు."
            + (
                f" పొందిన NIPHM మార్గదర్శకాలలో {crop_name} ({cond}) గురించి ఉన్న మచ్చలు, రంగు మారడం లేదా రంధ్రాల లక్షణాలను మీ పొలంలోని ఆకులతో సరిపోల్చండి."
                if has_docs
                else " తగిన NIPHM లక్షణ ఆధారాలు లభించలేదు; ఆకుల పైభాగం మరియు కింది భాగాన్ని గమనించండి."
            )
        )
        s4 = (
            "పొందిన NIPHM ఆధారాల ప్రకారం అధిక గాలి తేమ, అనుకూల ఉష్ణోగ్రత, నీరు నిలవడం, దగ్గరగా నాటడం లేదా పాత వ్యాధిగ్రస్త అవశేషాలు దోహదపడే సంభావ్య కారకాలు కావచ్చు (ఖచ్చితమైన కారణంగా నిర్ధారించబడలేదు)."
            if has_docs
            else "దోహదపడే కారకాలకు తగిన అధికారిక ఆధారాలు లభించలేదు; పొలంలో తేమ మరియు మురుగునీటి పారుదల పరిస్థితులను తనిఖీ చేయండి."
        )
        s6 = (
            "NIPHM నివారణ చర్యలు: పొలం పరిశుభ్రత పాటించండి, దెబ్బతిన్న ఆకులను తొలగించండి, సరైన మొక్కల దూరం మరియు నీటి పారుదల ఉంచండి, పంట మార్పిడి మరియు నిరోధక రకాలను ఉపయోగించండి."
            if has_docs
            else "సాధారణ నివారణ (అధికారిక నిర్ధారణ లేదు): పొలం శుభ్రంగా ఉంచండి, పంట మార్పిడి మరియు ఆరోగ్యకరమైన విత్తనాలు వాడండి."
        )
        s7 = (
            "1. తక్షణ చర్య: లక్షణాలు ఉన్న మొక్కలను గుర్తించి, తడి ఆకుల ద్వారా వ్యాప్తి చెందకుండా జాగ్రత్త పడండి.\n"
            "2. ప్రభావిత మొక్కల నిర్వహణ: తీవ్రంగా సోకిన భాగాలను సురక్షితంగా తొలగించి దూరంగా నాశనం చేయండి.\n"
            "3. రాబోయే కొద్ది రోజుల పర్యవేక్షణ: 3–5 రోజుల పాటు కొత్త మచ్చలు లేదా వ్యాప్తి పెరుగుతుందో గమనించండి.\n"
            "4. సాగు మరియు జీవ నియంత్రణ: క్రింది NIPHM పత్రాలలో సూచించిన జీవ నియంత్రణ మరియు సాగు పద్ధతులకు ప్రాధాన్యత ఇవ్వండి.\n"
            "5. రసాయన నియంత్రణ: క్రింది NIPHM ఆధారాలలో స్పష్టంగా ఉన్నప్పుడే లేబుల్ సూచనల ప్రకారం KVK నిర్ధారణ తర్వాత మాత్రమే వాడండి."
        )
        s8 = "KVK లేదా వ్యవసాయ అధికారిని ఎప్పుడు సంప్రదించాలి: ఫలితం అనిశ్చితంగా ఉన్నప్పుడు, ప్రయోగాత్మక (Experimental) పంట అయినప్పుడు, వ్యాధి తీవ్రంగా మారినప్పుడు లేదా పొలం లక్షణాలు భిన్నంగా ఉన్నప్పుడు. ఇది ప్రయోగశాల నిర్ధారణకు ప్రత్యామ్నాయం కాదు."
    else:
        s2 = (
            f"Image observation boundary: Single-photo visual screening reflects visible upper-foliage patterns only and cannot detect invisible symptoms (roots, internal vascular tissues). "
            + (
                f"Compare visible spots, yellowing, holes, or necrotic lesions on your leaf against the {crop_name} ({cond}) symptoms documented in the retrieved NIPHM excerpts."
                if has_docs
                else f"Insufficient NIPHM symptom documentation was retrieved for {crop_name} ({cond}); examine both leaf surfaces carefully in the field."
            )
        )
        s4 = (
            f"Possible contributing factors cited in agricultural documentation (not confirmed causes): favorable humidity/temperature, prolonged leaf wetness, poor drainage, infected crop debris, vector/pest activity, or nutrient imbalances."
            if has_docs
            else "Insufficient official evidence retrieved to confirm crop-specific contributing factors; inspect field drainage, moisture retention, and neighboring pest pressure."
        )
        s6 = (
            "NIPHM preventive measures: Maintain field sanitation, remove and safely destroy infected debris, follow crop rotation, ensure adequate plant spacing and drainage, avoid excess overhead moisture, and prefer resistant cultivars where documented."
            if has_docs
            else "General prevention (no exact NIPHM match retrieved): Practice field hygiene, ensure good drainage, use clean seed, and rotate crops."
        )
        s7 = (
            "1. Immediate action: Mark symptomatic plants and avoid working wet foliage between affected and healthy rows.\n"
            "2. Manage affected plants: Prune and safely dispose of severely damaged leaves away from the field.\n"
            "3. Monitor over next 3–5 days: Track whether lesions expand or spread to upper leaves.\n"
            "4. Cultural & biological options: Prioritize sanitation, spacing, and NIPHM-supported biocontrol practices below.\n"
            "5. Chemical management: "
            + (
                "Consider chemical inputs only where explicitly listed in the retrieved NIPHM sources below, strictly following label precautions and local extension verification."
                if has_docs
                else "Insufficient official evidence retrieved — do NOT apply synthetic chemicals or unverified dosages without KVK approval."
            )
        )
        s8 = (
            "Contact your local Krishi Vigyan Kendra (KVK) or agricultural officer whenever confidence is uncertain, crop coverage is experimental, damage spreads rapidly, or field symptoms do not match. AI screening is not a laboratory-confirmed diagnosis."
        )

    return StructuredDiseaseGuidance(
        crop_name=s1,
        observed_symptoms=s2,
        possible_disease=s3,
        contributing_factors=s4,
        weather_observations=s5,
        preventive_measures=s6,
        recommended_next_steps=s7,
        expert_consultation=s8,
    )


def _format_summary_from_8_sections(
    sections: StructuredDiseaseGuidance,
    language: Literal["en", "hi", "te"],
) -> str:
    labels = _SECTION_LABELS.get(language, _SECTION_LABELS["en"])
    vals = (
        sections.crop_name,
        sections.observed_symptoms,
        sections.possible_disease,
        sections.contributing_factors,
        sections.weather_observations,
        sections.preventive_measures,
        sections.recommended_next_steps,
        sections.expert_consultation,
    )
    return "\n\n".join(f"{lbl}: {val}" for lbl, val in zip(labels, vals))


def _parse_groq_5_narrative_json(reply_text: str) -> Optional[dict[str, str]]:
    """Parse JSON dict with the 5 evidence-grounded narrative keys cleanly, even if fenced."""
    if not reply_text:
        return None
    raw = reply_text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None

    required = (
        "observed_symptoms",
        "contributing_factors",
        "preventive_measures",
        "recommended_next_steps",
        "expert_consultation",
    )
    cleaned: dict[str, str] = {}
    for key in required:
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            cleaned[key] = val.strip()
        elif isinstance(val, list) and val:
            cleaned[key] = "\n".join(str(x).strip() for x in val if str(x).strip())
    return cleaned if len(cleaned) >= 4 else None


class DiseaseDetectionService:
    """
    Two-stage plant-conditioned disease and pest analysis service:
      1. Identify the plant species with BioCLIP and require ready_for_disease_detection=True.
      2. Confirm the verified crop has a trained disease head, enforce crop-tier thresholds & OOD gates.
      3. Ground 8 structured farmer sections in crop-validated NIPHM RAG passages + live local weather
         (or explicit unavailable notice) + optional Groq explanation in English, Hindi, or Telugu.
    """

    def __init__(
        self,
        plant_identification_service: PlantIdentificationService,
        disease_classifier: BaseDiseaseClassifier | None = None,
        retrieval_service: KnowledgeRetrievalService | None = None,
        chat_service: GroqChatService | None = None,
        weather_service: WeatherService | None = None,
        confidence_threshold: float | None = None,
        min_margin: float | None = None,
    ) -> None:
        self.plant_identification_service = plant_identification_service
        self.disease_classifier = disease_classifier or TorchvisionDiseaseClassifier()
        self.retrieval_service = retrieval_service
        self.chat_service = chat_service
        self.weather_service = weather_service or WeatherService()
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else DEFAULT_DISEASE_CONFIDENCE_THRESHOLD
        )
        self.min_margin = min_margin if min_margin is not None else DEFAULT_DISEASE_MIN_MARGIN

    def get_supported_crops_info(self) -> SupportedCropsResponse:
        if not self.disease_classifier.is_loaded:
            self.disease_classifier.load()
        return SupportedCropsResponse(
            model_info=self.disease_classifier.get_model_info(),
            classes_by_crop=self.disease_classifier.get_classes_by_crop(),
        )

    async def _safe_get_weather(
        self,
        latitude: Optional[float],
        longitude: Optional[float],
        location_name: Optional[str],
    ) -> WeatherSnapshot:
        try:
            return await self.weather_service.get_current_weather(
                latitude=latitude,
                longitude=longitude,
                location_name=location_name,
            )
        except Exception:
            return WeatherSnapshot(
                available=False,
                status="unavailable",
                location_name=(location_name or "").strip() or None,
                message="Weather information unavailable.",
            )

    async def _retrieve_crop_guidance(
        self,
        crop_name: str,
        support_tier: str,
        disease_name: Optional[str],
        status: str,
        language: Literal["en", "hi", "te"],
        explain_with_ai: bool,
        plant_result: PlantIdentificationResponse,
        top: Optional[DiseaseCandidate],
        alternatives: list[DiseaseCandidate],
        margin: Optional[float],
        is_ood: bool,
        uncertainty_reasons: list[str],
        weather: WeatherSnapshot,
        crop_identification_source: Literal["bioclip", "farmer_confirmed"] = "bioclip",
        symptom_cues: list[ZeroShotSymptomCue] | None = None,
        observed_symptoms: Optional[str] = None,
    ) -> Optional[DiseaseGuidanceSummary]:
        if self.retrieval_service is None:
            fallback_sections = _build_8_section_baseline(
                crop_name=crop_name,
                support_tier=support_tier,
                disease_name=disease_name,
                status=status,
                kb_status="retrieval_unavailable",
                language=language,
                matched_chunks=[],
                plant_result=plant_result,
                top=top,
                alternatives=alternatives,
                margin=margin,
                is_ood=is_ood,
                uncertainty_reasons=uncertainty_reasons,
                weather=weather,
                crop_identification_source=crop_identification_source,
                symptom_cues=symptom_cues,
                observed_symptoms=observed_symptoms,
            )
            return DiseaseGuidanceSummary(
                summary=_format_summary_from_8_sections(fallback_sections, language),
                language=language,
                rag_grounded=False,
                insufficient_evidence=True,
                knowledge_base_status="retrieval_unavailable",
                structured_sections=fallback_sections,
                sources=[],
            )

        symptom_keywords: list[str] = []
        if observed_symptoms:
            symptom_keywords.append(observed_symptoms)
        if symptom_cues:
            non_healthy_cues = [c for c in symptom_cues if c.key != "healthy_foliage"]
            for cue in non_healthy_cues[:2]:
                if cue.rag_keywords:
                    symptom_keywords.append(cue.rag_keywords)
        extra_symptom_str = " ".join(symptom_keywords).strip()

        if status == "healthy_detected":
            rag_query = f"{crop_name} {extra_symptom_str} field scouting preventive integrated pest management".strip()
        elif status == "detected" and disease_name:
            clean_condition = _clean_condition_name(disease_name)
            rag_query = (
                f"{crop_name} {clean_condition} {extra_symptom_str} symptoms causes cultural biological preventive "
                f"integrated pest management"
            ).strip()
        elif status == "unsupported_crop" and extra_symptom_str:
            rag_query = (
                f"{crop_name} {extra_symptom_str} pest disease symptoms biological cultural preventive "
                f"integrated pest management"
            ).strip()
        else:
            rag_query = f"{crop_name} {extra_symptom_str} pest disease monitoring field scouting integrated pest management".strip()

        priority_condition = (
            disease_name
            if status == "detected"
            else (observed_symptoms or (symptom_cues[0].label if symptom_cues and symptom_cues[0].key != "healthy_foliage" else None))
        )

        matched_chunks: list[RetrievedKnowledgeChunk] = []
        citations: list[ChatSourceCitation] = []
        kb_status = "no_relevant_evidence"

        try:
            search_res = self.retrieval_service.search_knowledge(rag_query, top_k=20)
            crop_check = validate_chunks_for_query_crops(rag_query, list(search_res.results))
            matched_chunks = _prioritize_disease_chunks(
                crop_check.matched_chunks,
                disease_name=priority_condition,
                limit=4,
            )
            if matched_chunks:
                kb_status = "grounded"
                citations = _build_sources(matched_chunks)
        except Exception as exc:
            logger.warning("RAG retrieval during disease detection failed: %s", exc)
            kb_status = "retrieval_unavailable"

        excerpts = [c.chunk_text.strip()[:450] for c in matched_chunks[:3]]
        sections = _build_8_section_baseline(
            crop_name=crop_name,
            support_tier=support_tier,
            disease_name=disease_name,
            status=status,
            kb_status=kb_status,
            language=language,
            matched_chunks=matched_chunks,
            plant_result=plant_result,
            top=top,
            alternatives=alternatives,
            margin=margin,
            is_ood=is_ood,
            uncertainty_reasons=uncertainty_reasons,
            weather=weather,
            crop_identification_source=crop_identification_source,
            symptom_cues=symptom_cues,
            observed_symptoms=observed_symptoms,
        )
        base_summary = _format_summary_from_8_sections(sections, language)

        ai_used = False
        ai_model = None
        if explain_with_ai and self.chat_service is not None and status in {"detected", "healthy_detected", "uncertain_disease", "unsupported_crop"}:
            lang_instruction = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["en"])
            if status == "detected" and disease_name:
                status_line = (
                    f"Crop: {crop_name} (tier: {support_tier}). "
                    f"Visual classifier candidate: {disease_name} (calibrated confidence: {top.confidence:.2%}). "
                    + (f"Farmer reported symptoms: {observed_symptoms}. " if observed_symptoms else "")
                    + "Do NOT invent any other disease name."
                )
            elif status == "healthy_detected":
                status_line = (
                    f"Crop: {crop_name}. Classifier indicates Healthy leaf appearance (single-photo visual screen)."
                )
            elif status == "uncertain_disease":
                status_line = (
                    f"Crop: {crop_name}, top candidate '{disease_name or 'unknown'}' was UNCERTAIN. "
                    + (f"Farmer reported symptoms: {observed_symptoms}. " if observed_symptoms else "")
                    + "State clearly this is NOT a confirmed diagnosis."
                )
            else:
                cue_summary = (
                    "; ".join(f"{c.label} (BioCLIP similarity {c.similarity:.3f})" for c in (symptom_cues or [])[:3])
                    or "No visual symptom cues returned"
                )
                status_line = (
                    f"Crop: {crop_name} (Zero-Shot Visual Screening + NIPHM Advisory Mode — no trained EfficientNet-B0 head exists for {crop_name}). "
                    f"BioCLIP zero-shot visual symptom cues from the photo: {cue_summary}. "
                    + (f"Farmer reported symptoms: {observed_symptoms}. " if observed_symptoms else "")
                    + f"Explain possible {crop_name} problems matching these cues grounded ONLY in the retrieved NIPHM manuals. "
                    f"Do NOT claim an EfficientNet-B0 disease classification or invent trained model probability percentages or pesticide dosages."
                )

            weather_line = (
                sections.weather_observations
                if weather.available
                else "Weather information unavailable."
            )

            chat_prompt = (
                f"{status_line}\n"
                f"Weather context: {weather_line}\n"
                f"Evidence status: {'GROUNDED NIPHM passages supplied' if kb_status == 'grounded' else 'INSUFFICIENT OFFICIAL EVIDENCE FOUND'}.\n"
                f"Task: {lang_instruction} Return ONLY a valid JSON object (no markdown outside JSON) with exact keys:\n"
                f'{{\n'
                f'  "observed_symptoms": "...",\n'
                f'  "contributing_factors": "...",\n'
                f'  "preventive_measures": "...",\n'
                f'  "recommended_next_steps": "...",\n'
                f'  "expert_consultation": "..."\n'
                f'}}\n\n'
                f"Strict Grounding & Safety Rules:\n"
                f"- observed_symptoms: Clearly distinguish what single-photo visual screening can screen vs symptoms described in retrieved NIPHM sources; NEVER claim invisible root/vascular symptoms were seen.\n"
                f"- contributing_factors: Explain humidity, temperature, moisture, drainage, debris, pest or nutrient factors ONLY as possible factors supported in retrieved sources (never as confirmed cause).\n"
                f"- preventive_measures: Sanitation, crop rotation, spacing, drainage/irrigation, debris removal, resistant cultivars from NIPHM.\n"
                f"- recommended_next_steps: Clear numbered sequence 1) Immediate action, 2) Manage affected plants, 3) Monitor next few days, 4) Cultural/biological methods, 5) Chemical management ONLY if explicitly supported in retrieved NIPHM passages with label precautions. Do NOT invent pesticides, dosages, concentrations, or spray intervals.\n"
                f"- expert_consultation: When to contact KVK / agricultural officer + reminder that AI screening is not laboratory-confirmed.\n"
                f"- Preserve accurate Latin scientific disease names and exact retrieved product names cleanly."
            )
            try:
                ai_res = await self.chat_service.generate_grounded_reply(
                    message=chat_prompt,
                    top_k=4,
                    use_rag=(kb_status == "grounded"),
                    pre_retrieved_chunks=matched_chunks,
                    pre_kb_status=kb_status,
                    max_completion_tokens=4096,
                )
                parsed_narratives = _parse_groq_5_narrative_json(ai_res.reply)
                if parsed_narratives is not None:
                    sections = StructuredDiseaseGuidance(
                        crop_name=sections.crop_name,
                        observed_symptoms=parsed_narratives.get("observed_symptoms", sections.observed_symptoms),
                        possible_disease=sections.possible_disease,
                        contributing_factors=parsed_narratives.get("contributing_factors", sections.contributing_factors),
                        weather_observations=sections.weather_observations,
                        preventive_measures=parsed_narratives.get("preventive_measures", sections.preventive_measures),
                        recommended_next_steps=parsed_narratives.get("recommended_next_steps", sections.recommended_next_steps),
                        expert_consultation=parsed_narratives.get("expert_consultation", sections.expert_consultation),
                    )
                    base_summary = _format_summary_from_8_sections(sections, language)
                else:
                    logger.warning(
                        "Groq 5-narrative JSON parse fell back to baseline sections (crop=%s, status=%s, lang=%s, reply_len=%d).",
                        crop_name,
                        status,
                        language,
                        len(ai_res.reply or ""),
                    )
                    base_summary = ai_res.reply or _format_summary_from_8_sections(sections, language)
                ai_used = True
                ai_model = ai_res.model
                if ai_res.sources:
                    citations = ai_res.sources
                    kb_status = ai_res.knowledge_base_status
            except GroqServiceError as exc:
                logger.warning(
                    "Groq explanation skipped/fallback (%s, crop=%s, status=%s, lang=%s): %s",
                    exc.error_code,
                    crop_name,
                    status,
                    language,
                    exc.message,
                )

        return DiseaseGuidanceSummary(
            summary=base_summary,
            language=language,
            rag_grounded=(kb_status == "grounded"),
            insufficient_evidence=(kb_status != "grounded"),
            knowledge_base_status=kb_status,
            structured_sections=sections,
            sources=citations,
            retrieved_excerpts=excerpts,
            ai_explanation_used=ai_used,
            ai_model=ai_model,
        )

    async def detect_disease(
        self,
        file: UploadFile,
        plant_part: PlantPartHint = "unknown",
        language: Literal["en", "hi", "te"] = "en",
        include_guidance: bool = True,
        explain_with_ai: bool = False,
        location_name: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        additional_files: Optional[list[UploadFile]] = None,
        farmer_confirmed_crop: Optional[str] = None,
        observed_symptoms: Optional[str] = None,
    ) -> DiseaseDetectResponse:
        cleaned_symptoms = (observed_symptoms or "").strip()[:400] or None
        # 1. Validate image integrity and dimensions up front
        validated = await validate_and_preprocess_image(file)
        await file.seek(0)
        for extra in (additional_files or [])[:3]:
            if extra is not None and hasattr(extra, "seek"):
                await extra.seek(0)

        # 2. Always execute BioCLIP plant identification first
        plant_result = await self.plant_identification_service.identify_plant(
            file=file,
            plant_part=plant_part,
            top_k=3,
            additional_files=additional_files,
        )
        disease_model_info = self.disease_classifier.get_model_info()
        identified_crop = (
            plant_result.predicted_plant.plant_name
            if plant_result.predicted_plant is not None
            else None
        )
        crop_identification_source: Literal["bioclip", "farmer_confirmed"] = "bioclip"
        bioclip_verified = bool(plant_result.ready_for_disease_detection and identified_crop is not None)

        # Weather lookup is strictly optional & non-blocking
        weather = await self._safe_get_weather(latitude, longitude, location_name)

        # 3. Strict safety gate unless farmer explicitly confirmed crop for assisted screening
        if not plant_result.ready_for_disease_detection or identified_crop is None:
            normalized_confirmed: Optional[str] = None
            raw_confirmed = (farmer_confirmed_crop or "").strip()
            if raw_confirmed:
                registry = disease_model_info.crop_support_registry or {}
                known_names = (
                    list(registry.keys())
                    + list(disease_model_info.supported_crops or [])
                    + list(disease_model_info.experimental_crops or [])
                    + list(disease_model_info.unsupported_crops or [])
                )
                lookup = {name.lower(): name for name in known_names}
                normalized_confirmed = lookup.get(raw_confirmed.lower())
                if normalized_confirmed is None and plant_result.predicted_plant is not None:
                    if plant_result.predicted_plant.plant_name.lower() == raw_confirmed.lower():
                        normalized_confirmed = plant_result.predicted_plant.plant_name

            if normalized_confirmed is None:
                registry = disease_model_info.crop_support_registry or {}
                inferred_tier = registry.get(identified_crop, "unverified") if identified_crop else "unverified"
                return DiseaseDetectResponse(
                    success=True,
                    status="plant_identification_uncertain",
                    disease_detection_executed=False,
                    identified_crop=identified_crop,
                    crop_identification_source="bioclip",
                    bioclip_verified=False,
                    screening_mode="uncertain_blocked",
                    advisory_mode=False,
                    observed_symptoms_input=cleaned_symptoms,
                    supported_for_disease_detection=False,
                    crop_support_tier=inferred_tier,
                    predicted_disease=None,
                    alternative_diseases=[],
                    confidence_threshold=self.confidence_threshold,
                    min_margin=self.min_margin,
                    uncertainty_reasons=list(plant_result.uncertainty_reasons),
                    low_confidence_guidance=plant_result.low_confidence_guidance,
                    plant_part_hint=plant_part,
                    image_metadata=validated.metadata,
                    image_quality=plant_result.image_quality,
                    images_analyzed_count=plant_result.images_analyzed_count,
                    plant_identification=plant_result,
                    model_info=disease_model_info,
                    weather=weather,
                    agricultural_guidance=None,
                    message=(
                        "Disease detection was skipped because BioCLIP plant species identification "
                        "did not pass uncertainty gates. Please upload a clearer plant photograph."
                    ),
                )

            identified_crop = normalized_confirmed
            crop_identification_source = "farmer_confirmed"
            bioclip_verified = False

        # 4. Lazily load and require loaded disease classifier weights
        if not self.disease_classifier.is_loaded:
            if not is_low_memory_mode() and disease_model_info.load_error is None:
                self.disease_classifier.load()
                disease_model_info = self.disease_classifier.get_model_info()

        if not self.disease_classifier.is_loaded:
            raise DiseaseModelNotReadyError(
                message=(
                    disease_model_info.load_error
                    or (
                        "Disease classification model (EfficientNet-B0) is temporarily disabled in "
                        "low-memory mode (LOW_MEMORY_MODE=true) to keep the server stable within 512 MB RAM."
                        if is_low_memory_mode()
                        else "Disease classifier weights are not loaded."
                    )
                ),
                model_info=disease_model_info,
                image_metadata=validated.metadata,
                plant_identification=plant_result,
                identified_crop=identified_crop,
            )

        # Free BioCLIP before EfficientNet-B0 inference ONLY for trained crops; keep it loaded
        # for unsupported crops so zero-shot symptom cues never trigger a costly reload.
        resolve_fn = getattr(self.disease_classifier, "resolve_supported_crop", None)
        is_trained_crop = (
            resolve_fn(identified_crop) is not None if callable(resolve_fn) else True
        )
        if is_trained_crop:
            plant_clf = getattr(self.plant_identification_service, "classifier", None)
            unload_plant_fn = getattr(plant_clf, "unload", None)
            if callable(unload_plant_fn) and getattr(plant_clf, "is_loaded", False):
                unload_plant_fn()

        # 5. Reject crops outside the trained disease head safely (never predict wrong crop diseases)
        try:
            cls_output = self.disease_classifier.predict_for_crop(
                image=validated.image,
                crop_name=identified_crop,
                top_k=3,
            )
        except UnsupportedCropForDiseaseError:
            symptom_cues: list[ZeroShotSymptomCue] = []
            plant_clf = getattr(self.plant_identification_service, "classifier", None)
            predict_cues_fn = getattr(plant_clf, "predict_symptom_cues", None)
            if callable(predict_cues_fn) and getattr(plant_clf, "is_loaded", False):
                try:
                    raw_cues = predict_cues_fn(validated.image, top_k=3)
                    symptom_cues = [
                        ZeroShotSymptomCue(
                            key=c.key,
                            label=c.label,
                            similarity=c.similarity,
                            relative_score=c.relative_score,
                            rag_keywords=c.rag_keywords,
                        )
                        for c in raw_cues
                    ]
                except Exception as exc:
                    logger.warning("BioCLIP zero-shot symptom screening fallback: %s", type(exc).__name__)

            guidance = (
                await self._retrieve_crop_guidance(
                    crop_name=identified_crop,
                    support_tier="unsupported",
                    disease_name=None,
                    status="unsupported_crop",
                    language=language,
                    explain_with_ai=explain_with_ai,
                    plant_result=plant_result,
                    top=None,
                    alternatives=[],
                    margin=None,
                    is_ood=False,
                    uncertainty_reasons=["crop_not_supported_by_disease_model"],
                    weather=weather,
                    crop_identification_source=crop_identification_source,
                    symptom_cues=symptom_cues,
                    observed_symptoms=cleaned_symptoms,
                )
                if include_guidance
                else None
            )
            supported_str = ", ".join(self.disease_classifier.supported_crops) or "none"
            top_cue_note = (
                f" BioCLIP visual cue: {symptom_cues[0].label}."
                if symptom_cues
                else ""
            )
            return DiseaseDetectResponse(
                success=True,
                status="unsupported_crop",
                disease_detection_executed=False,
                identified_crop=identified_crop,
                crop_identification_source=crop_identification_source,
                bioclip_verified=bioclip_verified,
                screening_mode="zero_shot_bioclip_rag",
                advisory_mode=True,
                zero_shot_symptom_cues=symptom_cues,
                observed_symptoms_input=cleaned_symptoms,
                supported_for_disease_detection=False,
                crop_support_tier="unsupported",
                predicted_disease=None,
                alternative_diseases=[],
                confidence_threshold=self.confidence_threshold,
                min_margin=self.min_margin,
                uncertainty_reasons=["crop_not_supported_by_disease_model"],
                low_confidence_guidance=(
                    f"Trained EfficientNet-B0 heads cover {supported_str} (and 7 experimental crops); "
                    f"zero-shot BioCLIP visual cues and verified {identified_crop} NIPHM manuals are used for this advisory."
                ),
                plant_part_hint=plant_part,
                image_metadata=validated.metadata,
                image_quality=plant_result.image_quality,
                images_analyzed_count=plant_result.images_analyzed_count,
                plant_identification=plant_result,
                model_info=disease_model_info,
                weather=weather,
                agricultural_guidance=guidance,
                message=(
                    f"Zero-Shot Visual Screening + NIPHM Advisory generated for {identified_crop} "
                    f"({'farmer-confirmed' if not bioclip_verified else 'BioCLIP-identified'}).{top_cue_note}"
                ),
            )

        # 6. Check disease prediction confidence and margin gates (stricter for experimental crops)
        ranked = cls_output.candidates
        top = ranked[0]
        alts = ranked[1:3]
        margin = cls_output.probability_margin
        support_tier = getattr(cls_output, "crop_support_tier", "supported")
        effective_conf_thr = max(self.confidence_threshold, 0.70) if support_tier == "experimental" else self.confidence_threshold
        effective_margin = max(self.min_margin, 0.20) if support_tier == "experimental" else self.min_margin

        uncertainty_reasons: list[str] = []
        if cls_output.is_out_of_distribution:
            uncertainty_reasons.append("out_of_distribution_image")
        if top.confidence < effective_conf_thr:
            uncertainty_reasons.append("below_disease_confidence_threshold")
        if margin is not None and margin < effective_margin:
            uncertainty_reasons.append("below_disease_probability_margin")

        cal_note = (
            f"Constrained probability calibration (T={cls_output.calibration_temperature:.2f}, T>=1.0 "
            f"preserving label-smoothing conservatism so out-of-domain field errors are not sharpened). "
            f"Visual confidence under unseen field lighting/backgrounds still requires KVK/expert verification."
        )
        tier_note = (
            " [Experimental crop tier: stricter uncertainty thresholds applied (0.70 confidence / 0.20 margin); confirm with a KVK officer.]"
            if support_tier == "experimental"
            else ""
        )

        assisted_note = (
            " [Farmer-confirmed crop: BioCLIP species check was uncertain; Stage-2 screening is NOT AI species-verified.]"
            if crop_identification_source == "farmer_confirmed"
            else ""
        )
        subject_phrase = (
            f"Crop farmer-confirmed (not AI species-verified) as {identified_crop}"
            if crop_identification_source == "farmer_confirmed"
            else f"Plant identified as {identified_crop}"
        )

        if uncertainty_reasons:
            final_status = "uncertain_disease"
            low_guidance = UNCERTAIN_DISEASE_GUIDANCE
            msg = (
                f"{subject_phrase} ({support_tier}), but disease classification is uncertain "
                f"(top candidate '{top.disease_name}' confidence={top.confidence:.2f}, margin={margin}, "
                f"ood_similarity={cls_output.ood_similarity}, logit_energy={getattr(cls_output, 'logit_energy', None)})."
                f"{tier_note}{assisted_note}"
            )
        elif top.is_healthy:
            final_status = "healthy_detected"
            low_guidance = None
            msg = (
                f"{subject_phrase}; leaf image matches 'Healthy' class "
                f"(visual screen only, not lab verification).{tier_note}{assisted_note}"
            )
        else:
            final_status = "detected"
            low_guidance = None
            msg = (
                f"{subject_phrase}; top visual disease candidate is "
                f"'{top.disease_name}' (unconfirmed visual model prediction).{tier_note}{assisted_note}"
            )

        guidance = (
            await self._retrieve_crop_guidance(
                crop_name=identified_crop,
                support_tier=support_tier,
                disease_name=top.disease_name if final_status in {"detected", "uncertain_disease"} else None,
                status=final_status,
                language=language,
                explain_with_ai=explain_with_ai,
                plant_result=plant_result,
                top=top,
                alternatives=alts,
                margin=margin,
                is_ood=cls_output.is_out_of_distribution,
                uncertainty_reasons=uncertainty_reasons,
                weather=weather,
                crop_identification_source=crop_identification_source,
                observed_symptoms=cleaned_symptoms,
            )
            if include_guidance
            else None
        )

        return DiseaseDetectResponse(
            success=True,
            status=final_status,
            disease_detection_executed=True,
            identified_crop=identified_crop,
            crop_identification_source=crop_identification_source,
            bioclip_verified=bioclip_verified,
            screening_mode="trained_crop_head",
            advisory_mode=False,
            observed_symptoms_input=cleaned_symptoms,
            supported_for_disease_detection=(support_tier == "supported"),
            crop_support_tier=support_tier,
            predicted_disease=top,
            alternative_diseases=alts,
            confidence_threshold=effective_conf_thr,
            min_margin=effective_margin,
            probability_margin=margin,
            calibration_temperature=cls_output.calibration_temperature,
            ood_similarity=cls_output.ood_similarity,
            ood_threshold=cls_output.ood_threshold,
            logit_energy=getattr(cls_output, "logit_energy", None),
            ood_energy_threshold=getattr(cls_output, "ood_energy_threshold", None),
            is_out_of_distribution=cls_output.is_out_of_distribution,
            confidence_calibration_note=cal_note + tier_note + assisted_note,
            uncertainty_reasons=uncertainty_reasons,
            low_confidence_guidance=low_guidance,
            plant_part_hint=plant_part,
            image_metadata=validated.metadata,
            image_quality=plant_result.image_quality,
            images_analyzed_count=plant_result.images_analyzed_count,
            plant_identification=plant_result,
            model_info=disease_model_info,
            weather=weather,
            agricultural_guidance=guidance,
            message=msg,
        )
