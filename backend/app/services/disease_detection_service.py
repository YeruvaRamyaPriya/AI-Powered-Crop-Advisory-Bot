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
from app.ai_models.lightweight_disease_classifier import LightweightUnsupportedCropError
from app.runtime_config import is_low_memory_mode
from app.schemas.disease_schema import (
    DiseaseCandidate,
    DiseaseDetectResponse,
    DiseaseGuidanceSummary,
    StructuredDiseaseGuidance,
    SupportedCropsResponse,
    WeatherSnapshot,
    ZeroShotSymptomCue,
)
from app.schemas.plant_schema import PlantIdentificationResponse, PlantPartHint
from app.services.groq_service import GroqChatService, GroqServiceError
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
            base = f"{crop_name} के लिए प्रशिक्षित रोग वर्गीकरण मॉडल नहीं है; BioCLIP ज़ीरो-शॉट दृश्य जांच सलाह (Advisory Mode) का उपयोग किया गया।"
            if cue_str:
                base += f" संभावित दृश्य संकेत: {cue_str}।"
            return f"{base}{obs_str}"
        if language == "te":
            base = f"{crop_name} పంటకు శిక్షణ పొందిన రోగ మోడల్ లేదు; BioCLIP జీరో-షాట్ దృశ్య పరిశీలన సలహా (Advisory Mode) ఉపయోగించబడింది."
            if cue_str:
                base += f" గమనించిన దృశ్య సంకేతాలు: {cue_str}."
            return f"{base}{obs_str}"
        base = f"Zero-Shot Visual Screening Advisory for {crop_name} (no trained EfficientNet-B0 head; not a calibrated disease classification score)."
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
    forecast_extra = f" | {weather.forecast_summary}" if weather.forecast_summary else ""
    if language == "hi":
        return f"स्थान: {loc} ({weather.source_provider}) | मौसम: {cond} | तापमान: {t_str} | आर्द्रता: {h_str} | वर्षा: {r_str} | हवा: {w_str}{forecast_extra}।"
    if language == "te":
        return f"ప్రాంతం: {loc} ({weather.source_provider}) | స్థితి: {cond} | ఉష్ణోగ్రత: {t_str} | తేమ: {h_str} | వర్షపాతం: {r_str} | గాలి: {w_str}{forecast_extra}."
    return f"Location: {loc} ({weather.source_provider}) | Condition: {cond} | Temperature: {t_str} | Humidity: {h_str} | Rainfall: {r_str} | Wind: {w_str}{forecast_extra}."


def _build_8_section_baseline(
    crop_name: str,
    support_tier: str,
    disease_name: Optional[str],
    status: str,
    language: Literal["en", "hi", "te"],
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
    s5 = _build_section_5_weather(weather, disease_name, status, language)

    if language == "hi":
        s2 = "फोटो से की गई जांच केवल अपलोड की गई पत्ती/पौधे की बाहरी छवि देखती है और अदृश्य लक्षण (जैसे जड़ सड़न या तने के अंदर का संक्रमण) नहीं देख सकती। खेत में पत्तियों के दोनों ओर की जांच करें।"
        s4 = "नमी, जल निकासी, सघन रोपण, मौसम और फसल अवशेष जैसे सामान्य कारक पौधों की समस्या को प्रभावित कर सकते हैं (यह पुष्ट कारण नहीं है)।"
        s6 = "सामान्य निवारक उपाय: खेत की स्वच्छता रखें, उचित जल निकासी व फसल दूरी बनाए रखें, प्रमाणित बीज चुनें और फसल चक्र अपनाएं।"
        s7 = (
            "1. तुरंत कदम: प्रभावित पौधों को चिह्नित करें और स्वस्थ पौधों से उपकरणों का संपर्क बचाएं।\n"
            "2. प्रभावित पौधों का प्रबंधन: अत्यधिक संक्रमित पत्तियों को सुरक्षित रूप से हटाएं।\n"
            "3. आगामी निगरानी: अगले 3–5 दिनों तक नए धब्बों या फैलाव की जांच करें।\n"
            "4. सस्य एवं जैविक नियंत्रण: स्वच्छता और सांस्कृतिक उपायों को प्राथमिकता दें।\n"
            "5. रासायनिक प्रबंधन: बिना KVK या कृषि अधिकारी की पुष्टि के कोई रासायनिक छिड़काव या खुराक न अपनाएं।"
        )
        s8 = "कृषि विज्ञान केंद्र (KVK) या कृषि अधिकारी से संपर्क कब करें: यदि पहचान अनिश्चित या प्रायोगिक (Experimental) है, लक्षण तेजी से फैल रहे हैं, या खेत की स्थिति भिन्न दिखती है। यह AI जांच प्रयोगशाला-पुष्ट निदान का विकल्प नहीं है।"
    elif language == "te":
        s2 = "ఫోటో దృశ్య పరిశీలన అప్‌లోడ్ చేసిన పైభాగ ఫోటోను మాత్రమే పరిశీలిస్తుంది; వేర్లు లేదా కాండం లోపలి కనిపించని లక్షణాలను గుర్తించలేదు. పొలంలో ఆకుల పైభాగం మరియు కింది భాగాన్ని గమనించండి."
        s4 = "తేమ, మురుగునీటి పారుదల, దగ్గరగా నాటడం, వాతావరణం మరియు పాత పంట అవశేషాలు వంటి సాధారణ కారకాలు ప్రభావితం చేయవచ్చు (ఖచ్చితమైన కారణంగా నిర్ధారించబడలేదు)."
        s6 = "సాధారణ నివారణ చర్యలు: పొలం శుభ్రంగా ఉంచండి, సరైన నీటి పారుదల మరియు మొక్కల దూరం పాటించండి, ఆరోగ్యకరమైన విత్తనాలు మరియు పంట మార్పిడి వాడండి."
        s7 = (
            "1. తక్షణ చర్య: లక్షణాలు ఉన్న మొక్కలను గుర్తించి, తడి ఆకుల ద్వారా వ్యాప్తి చెందకుండా జాగ్రత్త పడండి.\n"
            "2. ప్రభావిత మొక్కల నిర్వహణ: తీవ్రంగా సోకిన భాగాలను సురక్షితంగా తొలగించి దూరంగా నాశనం చేయండి.\n"
            "3. రాబోయే కొద్ది రోజుల పర్యవేక్షణ: 3–5 రోజుల పాటు కొత్త మచ్చలు లేదా వ్యాప్తి పెరుగుతుందో గమనించండి.\n"
            "4. సాగు మరియు జీవ నియంత్రణ: పొలం పరిశుభ్రత మరియు సాగు పద్ధతులకు ప్రాధాన్యత ఇవ్వండి.\n"
            "5. రసాయన నియంత్రణ: KVK లేదా వ్యవసాయ అధికారి నిర్ధారణ లేకుండా రసాయన మందులు లేదా మోతాదులు వాడవద్దు."
        )
        s8 = "KVK లేదా వ్యవసాయ అధికారిని ఎప్పుడు సంప్రదించాలి: ఫలితం అనిశ్చితంగా ఉన్నప్పుడు, ప్రయోగాత్మక (Experimental) పంట అయినప్పుడు, వ్యాధి తీవ్రంగా మారినప్పుడు లేదా పొలం లక్షణాలు భిన్నంగా ఉన్నప్పుడు. ఇది ప్రయోగశాల నిర్ధారణకు ప్రత్యామ్నాయం కాదు."
    else:
        s2 = "Image observation boundary: Single-photo visual screening reflects visible upper-foliage patterns only and cannot detect invisible symptoms (roots, internal vascular tissues). Examine both leaf surfaces carefully in the field."
        s4 = "General factors such as humidity, prolonged leaf wetness, poor drainage, planting density, weather, and crop debris can affect plant health (not confirmed causes)."
        s6 = "General preventive measures: Maintain field sanitation, ensure good drainage and plant spacing, use clean seed, and rotate crops."
        s7 = (
            "1. Immediate action: Mark symptomatic plants and avoid working wet foliage between affected and healthy rows.\n"
            "2. Manage affected plants: Prune and safely dispose of severely damaged leaves away from the field.\n"
            "3. Monitor over next 3–5 days: Track whether lesions expand or spread to upper leaves.\n"
            "4. Cultural & biological options: Prioritize field hygiene and preventive practices.\n"
            "5. Chemical management: Do not apply synthetic chemicals or unverified dosages without KVK or agricultural officer confirmation."
        )
        s8 = "Contact your local Krishi Vigyan Kendra (KVK) or agricultural officer whenever confidence is uncertain, crop coverage is experimental, damage spreads rapidly, or field symptoms do not match. AI screening is not a laboratory-confirmed diagnosis."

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


_SPECIFIC_FALLBACK_GUIDANCE: dict[tuple[str, str], dict[str, str]] = {
    ("potato", "early blight"): {
        "en": "Remove the older spotted lower leaves promptly and avoid wetting foliage while watering at the soil line. Keep plants spaced for airflow, rotate away from potato or tomato next season, and consult a local KVK if lesions spread.",
        "hi": "निचली पुरानी धब्बेदार पत्तियों को तुरंत हटा दें और पानी सीधे जड़ के पास दें ताकि पत्तियां सूखी रहें। पौधों के बीच हवा का बहाव बनाए रखें, अगले मौसम में आलू या टमाटर के अलावा दूसरी फसल से फसल-चक्र अपनाएं और बीमारी बढ़ने पर स्थानीय कृषि विज्ञान केंद्र से सलाह लें।",
        "te": "మచ్చలు పడిన దిగువ పాత ఆకులను వెంటనే తొలగించి, ఆకులు తడవకుండా నేల వద్దనే నీరు పోయండి. మొక్కల మధ్య గాలి ప్రసరణ ఉండేలా చూసి, వచ్చే సీజన్‌లో బంగాళాదుంప లేదా టమాటా కాకుండా పంట మార్పిడి చేయండి; మచ్చలు పెరిగితే స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("tomato", "early blight"): {
        "en": "Prune the lower affected leaves, stake plants off the soil, and mulch the base to reduce soil splash during watering. Water at the base rather than overhead, rotate crops next season, and check with a local KVK if spots continue spreading.",
        "hi": "नीचे की प्रभावित पत्तियों की छंटाई करें, पौधों को सहारा देकर मिट्टी से ऊपर रखें और मिट्टी के छींटे रोकने के लिए मल्चिंग करें। ऊपर से पानी देने से बचें, अगले मौसम में फसल चक्र अपनाएं और समस्या बढ़ने पर स्थानीय कृषि विज्ञान केंद्र से परामर्श लें।",
        "te": "దిగువన మచ్చలు ఉన్న ఆకులను కత్తిరించి, మొక్కలకు ఊతం కట్టి నేలకు తగలకుండా ఉంచండి మరియు నీటి తుంపర్లు పడకుండా మల్చింగ్ వేయండి. పైనుంచి నీరు పోయకుండా మొదలు వద్దనే పోయండి; మచ్చలు పెరిగితే స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("maize", "gray leaf spot"): {
        "en": "Monitor lower leaves closely and improve field airflow by avoiding overcrowded planting and excess moisture. After harvest, clear or turn under infected crop residue, rotate with a non-cereal crop next season, and consult a local KVK before taking further action.",
        "hi": "निचली पत्तियों की नियमित जांच करें और अधिक घनी बुवाई या अत्यधिक नमी से बचकर खेत में हवा का बहाव सुधारें। कटाई के बाद संक्रमित अवशेष हटाएं या मिट्टी में मिलाएं, अगले मौसम में गैर-अनाज फसल से फसल-चक्र अपनाएं और आगे की सलाह के लिए स्थानीय कृषि विज्ञान केंद्र से संपर्क करें।",
        "te": "దిగువ ఆకులను గమనిస్తూ, ఎక్కువ దట్టంగా నాటకుండా మరియు అధిక తేమ లేకుండా పొలంలో గాలి ప్రసరణ మెరుగుపరచండి. కోత తర్వాత వ్యాధిగ్రస్త అవశేషాలను తొలగించి, వచ్చే సీజన్‌లో పప్పుధాన్యాలు వంటి వేరే పంటతో పంట మార్పిడి చేయండి; తదుపరి చర్యలకు స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("cotton", "bacterial blight"): {
        "en": "Avoid walking or working in the field while cotton leaves are wet, as water splash and tools easily spread bacterial blight. Remove severely affected debris, plan for clean disease-free seed and crop rotation next season, and consult a local KVK to confirm management steps.",
        "hi": "कपास की पत्तियां गीली होने पर खेत में काम करने से बचें क्योंकि पानी की छींटों और औजारों से यह जीवाणु रोग तेजी से फैलता है। गंभीर रूप से प्रभावित अवशेष हटाएं, अगले मौसम में रोग-मुक्त स्वच्छ बीज व फसल-चक्र अपनाएं और प्रबंधन की पुष्टि के लिए स्थानीय कृषि विज्ञान केंद्र से सलाह लें।",
        "te": "పత్తి ఆకులు తడిగా ఉన్నప్పుడు పొలంలో పనిచేయకండి, ఎందుకంటే నీటి తుంపర్లు మరియు పనిముట్ల ద్వారా ఈ బ్యాక్టీరియా తెగులు వేగంగా వ్యాపిస్తుంది. తీవ్రంగా దెబ్బతిన్న అవశేషాలను తొలగించి, వచ్చే సీజన్‌లో శుభ్రమైన విత్తనాలు మరియు పంట మార్పిడి పాటించండి; తగిన సూచనలకు స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("potato", "late blight"): {
        "en": "Remove and safely destroy heavily affected plants or foliage immediately so spores do not spread across the field. Stop overhead irrigation, keep drainage clear to lower humidity, and contact your local KVK urgently for verification and action.",
        "hi": "अधिक प्रभावित पत्तियों या पौधों को तुरंत हटाकर सुरक्षित नष्ट करें ताकि रोग पूरे खेत में न फैले। ऊपर से सिंचाई बंद करें, जल निकासी सुधारकर नमी कम करें और जांच व तुरंत कार्रवाई के लिए स्थानीय कृषि विज्ञान केंद्र से संपर्क करें।",
        "te": "తీవ్రంగా దెబ్బతిన్న ఆకులు లేదా మొక్కలను వెంటనే తొలగించి పొలం బయట సురక్షితంగా నాశనం చేయండి. పైనుంచి నీటిపారుదల ఆపి, నీరు నిల్వకుండా కాలువలు సరిచేసి, తక్షణ నిర్ధారణ కోసం స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("tomato", "late blight"): {
        "en": "Remove and dispose of blighted foliage away from the field right away and stop overhead watering to keep leaves dry. Improve airflow with proper spacing, and consult your local KVK quickly because late blight spreads rapidly in cool, wet weather.",
        "hi": "झुलसा प्रभावित पत्तियों को तुरंत खेत से दूर हटाकर नष्ट करें और पत्तियों को सूखा रखने के लिए ऊपर से पानी देना बंद करें। उचित दूरी रखकर हवा का बहाव बढ़ाएं और ठंडे-नम मौसम में तेजी से फैलने के कारण तुरंत स्थानीय कृषि विज्ञान केंद्र से सलाह लें।",
        "te": "బ్లైట్ సోకిన ఆకులను వెంటనే పొలం బయట పారవేసి నాశనం చేయండి మరియు ఆకులు పొడిగా ఉండేలా పైనుంచి నీరు పోయడం ఆపండి. సరైన దూరంతో గాలి ప్రసరణ పెంచి, చల్లని తేమ వాతావరణంలో ఇది వేగంగా వ్యాపిస్తుంది కాబట్టి వెంటనే స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("wheat", "septoria leaf blotch"): {
        "en": "Track whether spots are moving from lower leaves toward the upper leaves and avoid excess nitrogen that creates dense, humid growth. Manage infected straw residue after harvest, rotate with a non-wheat crop, and consult a local KVK if upper leaves show damage.",
        "hi": "देखें कि धब्बे निचली पत्तियों से ऊपर की पत्तियों की ओर बढ़ रहे हैं या नहीं और अत्यधिक यूरिया से बचें जिससे घनी व नम वृद्धि होती है। कटाई के बाद संक्रमित भूसा/अवशेष का उचित प्रबंधन करें, फसल-चक्र अपनाएं और ऊपर की पत्तियां प्रभावित होने पर स्थानीय कृषि विज्ञान केंद्र से सलाह लें।",
        "te": "మచ్చలు దిగువ ఆకుల నుంచి పై ఆకులకు వ్యాపిస్తున్నాయో లేదో గమనించి, అధిక నైట్రోజన్ ఎరువులను తగ్గించండి. కోత తర్వాత వ్యాధిగ్రస్త అవశేషాలను సరిగ్గా నిర్వహించి, వచ్చే సీజన్‌లో పంట మార్పిడి చేయండి; పై ఆకులు దెబ్బతింటే స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("tomato", "bacterial spot"): {
        "en": "Avoid touching or pruning tomato plants while leaves are wet, since bacterial spot spreads easily on hands, tools, and water splash. Remove heavily spotted lower leaves, switch to base watering, and consult a local KVK to verify suitable protection.",
        "hi": "पत्तियां गीली होने पर टमाटर के पौधों को छूने या छांटने से बचें क्योंकि यह जीवाणु रोग हाथों, औजारों और पानी की छींटों से फैलता है। अधिक धब्बेदार निचली पत्तियां हटाएं, जड़ के पास पानी दें और उचित सुरक्षा के लिए स्थानीय कृषि विज्ञान केंद्र से सलाह लें।",
        "te": "ఆకులు తడిగా ఉన్నప్పుడు టమాటా మొక్కలను తాకకండి లేదా కత్తిరించకండి, ఎందుకంటే ఈ బ్యాక్టీరియా మచ్చలు చేతులు, పనిముట్లు మరియు నీటి తుంపర్ల ద్వారా వ్యాపిస్తాయి. తీవ్రమైన దిగువ ఆకులను తొలగించి, మొదలు వద్దనే నీరు పోసి, స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
}


def _uncertain_symptom_check_hint(
    disease_l: str,
    language: Literal["en", "hi", "te"],
) -> str:
    if any(tok in disease_l for tok in ("mosaic", "virus", "curl", "tungro", "rosette", "yellow leaf")):
        if language == "hi":
            return "ध्यान से देखें कि नई पत्तियों पर हल्के-गहरे हरे या पीले चितकबरे धब्बे, मुड़ना, सिकुड़ना या नीचे सफेद मक्खी/माहू दिख रहे हैं या नहीं।"
        if language == "te":
            return "కొత్త ఆకులపై లేత ఆకుపచ్చ-పసుపు మచ్చల నమూనా, ఆకులు ముడుచుకోవడం, ఎదుగుదల తగ్గడం లేదా ఆకుల కింద తెల్లదోమ/పేనుబంక ఉన్నాయో గమనించండి."
        return "Check new leaves for patchy light-and-dark green or yellow mottling, curling, stunted growth, or tiny whiteflies and aphids underneath."

    if any(tok in disease_l for tok in ("bacteria", "canker", "xanthomonas")):
        if language == "hi":
            return "देखें कि पत्तियों पर पानी से भीगे जैसे धब्बे या पीला घेरा है या नहीं, और गीली पत्तियों को छूने से बचें।"
        if language == "te":
            return "ఆకులపై నీరు ఇమిడినట్లుండే మచ్చలు లేదా వాటి చుట్టూ పసుపు వలయం ఉందో గమనించండి మరియు తడి ఆకులను తాకకండి."
        return "Check for water-soaked spots or yellow halos on leaves, and avoid handling wet foliage while observing."

    if any(tok in disease_l for tok in ("mite", "thrip", "aphid", "borer", "jassid", "hopper", "caterpillar", "leaffolder", "pest")):
        if language == "hi":
            return "पत्तियों के निचले हिस्से पर बारीक जाले, बहुत छोटे कीड़े, सिल्वर लकीरें या खाए हुए छेद ध्यान से देखें।"
        if language == "te":
            return "ఆకుల కింది భాగంలో సన్నని గూళ్ళు, చిన్న పురుగులు, వెండి రంగు గీతలు లేదా కొరికిన రంధ్రాలు ఉన్నాయో గమనించండి."
        return "Inspect leaf undersides closely for fine webbing, tiny insects, silvery streaks, or feeding holes."

    if any(tok in disease_l for tok in ("blight", "spot", "rust", "mildew", "scab", "anthracnose", "blotch", "mold")):
        if language == "hi":
            return "देखें कि धब्बे निचली पुरानी पत्तियों से ऊपर फैल रहे हैं या नहीं, और उन पर गोल छल्ले, पाउडर या जंग जैसे उभार हैं या नहीं।"
        if language == "te":
            return "మచ్చలు దిగువ పాత ఆకుల నుంచి పైకి వ్యాపిస్తున్నాయో, అలాగే వలయాకార మచ్చలు, తెల్ల పొడి లేదా తుప్పు వంటి పొక్కులు ఉన్నాయో గమనించండి."
        return "Check whether spots are spreading upward from lower older leaves, and note any concentric rings, powdery coating, or rusty raised marks."

    if language == "hi":
        return "तुलना करें कि लक्षण निचली पुरानी पत्तियों पर हैं या नई ऊपरी पत्तियों पर, और कितने पौधों में एक जैसा बदलाव दिख रहा है।"
    if language == "te":
        return "లక్షణాలు దిగువ పాత ఆకులపై ఉన్నాయా లేక కొత్త పై ఆకులపై ఉన్నాయా, మరియు ఎన్ని మొక్కల్లో కనిపిస్తున్నాయో గమనించండి."
    return "Note whether changes appear mainly on older lower leaves or new upper growth, and how many plants are affected."


_SPECIFIC_QUICK_RECOMMENDATIONS: dict[tuple[str, str], dict[str, str]] = {
    ("potato", "early blight"): {
        "en": "Remove spotted lower potato leaves and water only at the soil base.",
        "hi": "आलू की धब्बेदार निचली पत्तियां हटाएं और पानी केवल जड़ के पास दें।",
        "te": "మచ్చలున్న బంగాళాదుంప దిగువ ఆకులను తొలగించి, మొదలు వద్దనే నీరు పోయండి.",
    },
    ("tomato", "early blight"): {
        "en": "Prune affected lower tomato leaves, stake plants, and avoid wetting foliage.",
        "hi": "टमाटर की प्रभावित निचली पत्तियां छांटें, सहारा दें और पत्तियों को सूखा रखें।",
        "te": "దెబ్బతిన్న టమాటా దిగువ ఆకులను కత్తిరించి, ఊతం కట్టి ఆకులను పొడిగా ఉంచండి.",
    },
    ("maize", "gray leaf spot"): {
        "en": "Improve airflow around maize rows and clear infected residue after harvest.",
        "hi": "मक्के की कतारों में हवा का बहाव सुधारें और कटाई के बाद संक्रमित अवशेष हटाएं।",
        "te": "మొక్కజొన్న వరుసల్లో గాలి ప్రసరణ పెంచి, కోత తర్వాత దెబ్బతిన్న అవశేషాలను తొలగించండి.",
    },
    ("cotton", "bacterial blight"): {
        "en": "Avoid working in wet cotton fields and clean tools to stop bacterial spread.",
        "hi": "गीले कपास के खेत में काम करने से बचें और रोग फैलाव रोकने को औजार साफ रखें।",
        "te": "పత్తి ఆకులు తడిగా ఉన్నప్పుడు పనిచేయకండి మరియు వ్యాప్తి ఆపడానికి పనిముట్లు శుభ్రం చేయండి.",
    },
    ("potato", "late blight"): {
        "en": "Remove heavily blighted potato foliage immediately and contact your local KVK.",
        "hi": "अधिक झुलसी आलू की पत्तियां तुरंत हटाएं और स्थानीय कृषि विज्ञान केंद्र से संपर्क करें।",
        "te": "తీవ్రంగా దెబ్బతిన్న బంగాళాదుంప ఆకులను వెంటనే తొలగించి స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("tomato", "late blight"): {
        "en": "Remove blighted tomato leaves right away, stop overhead watering, and alert your KVK.",
        "hi": "झुलसी टमाटर पत्तियां तुरंत हटाएं, ऊपर से पानी रोकें और कृषि विज्ञान केंद्र को दिखाएं।",
        "te": "బ్లైట్ సోకిన టమాటా ఆకులను వెంటనే తొలగించి, పైనుంచి నీరు ఆపి కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
    },
    ("wheat", "septoria leaf blotch"): {
        "en": "Monitor whether spots move onto upper wheat leaves and avoid excess nitrogen.",
        "hi": "देखें कि धब्बे गेहूं की ऊपरी पत्तियों तक फैल रहे हैं या नहीं और अधिक यूरिया से बचें।",
        "te": "మచ్చలు గోధుమ పై ఆకులకు వ్యాపిస్తున్నాయో గమనించి అధిక నైట్రోజన్ తగ్గించండి.",
    },
    ("tomato", "bacterial spot"): {
        "en": "Do not prune wet tomato plants; remove heavily spotted lower leaves carefully.",
        "hi": "गीले टमाटर के पौधे न छांटें; अधिक धब्बेदार निचली पत्तियां सावधानी से हटाएं।",
        "te": "తడి టమాటా మొక్కలను కత్తిరించకండి; తీవ్రమైన దిగువ ఆకులను జాగ్రత్తగా తొలగించండి.",
    },
}


def _build_quick_recommendation(
    crop_name: Optional[str],
    disease_name: Optional[str],
    status: str,
    language: Literal["en", "hi", "te"],
) -> str:
    crop_clean = (crop_name or "").strip()
    disease_clean = (disease_name or "").strip()
    crop_l = crop_clean.lower()
    disease_l = disease_clean.lower()

    if status == "healthy_detected":
        if language == "hi":
            return f"नियमित रूप से {crop_clean or 'फसल'} की पत्तियां जांचें और जड़ के पास संतुलित सिंचाई जारी रखें।"
        if language == "te":
            return f"{crop_clean or 'పంట'} ఆకులను తరచుగా పరిశీలించి మొదలు వద్ద సమతుల్యంగా నీరు పోయండి."
        return f"Keep checking {crop_clean or 'your crop'} leaves regularly and maintain balanced soil-level watering."

    if status == "plant_identification_uncertain":
        if language == "hi":
            return "दिन की रोशनी में पत्ती की साफ, नजदीकी फोटो दोबारा अपलोड करें।"
        if language == "te":
            return "పగటి వెలుతురులో ఆకు యొక్క స్పష్టమైన దగ్గరి ఫోటోను మళ్ళీ అప్‌లోడ్ చేయండి."
        return "Retake a sharp, well-lit close-up photo of the leaf in natural daylight."

    if status == "unsupported_crop":
        if language == "hi":
            return f"{crop_clean or 'इस फसल'} की जांच के लिए स्थानीय कृषि विज्ञान केंद्र से सलाह लें।"
        if language == "te":
            return f"{crop_clean or 'ఈ పంట'} పరీక్ష కోసం స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
        return f"Consult your local KVK for guidance specific to {crop_clean or 'this crop'}."

    if status == "uncertain_disease":
        if any(tok in disease_l for tok in ("mosaic", "virus", "curl", "tungro", "rosette")):
            if language == "hi":
                return "नई पत्तियों के धब्बे जांचें और दिन की रोशनी में पत्ती के दोनों तरफ की साफ फोटो लें।"
            if language == "te":
                return "కొత్త ఆకులపై మచ్చలను గమనించి, పగటి వెలుతురులో ఆకు రెండు వైపులా స్పష్టమైన ఫోటో తీయండి."
            return "Inspect new leaves for mottling and retake a sharp daylight photo of both leaf sides."
        if language == "hi":
            return "प्रभावित पत्ती के ऊपर व नीचे की साफ फोटो दोबारा लें और बिना पुष्टि स्प्रे न करें।"
        if language == "te":
            return "దెబ్బతిన్న ఆకు పైభాగం, కింది భాగాన్ని స్పష్టంగా ఫోటో తీసి, నిర్ధారణ లేకుండా మందు వాడకండి."
        return "Retake a sharp daylight close-up of both leaf sides before applying any treatment."

    # Confirmed disease ('detected')
    exact = _SPECIFIC_QUICK_RECOMMENDATIONS.get((crop_l, disease_l))
    if exact is None:
        for (k_crop, k_dis), entry in _SPECIFIC_QUICK_RECOMMENDATIONS.items():
            if crop_l == k_crop and k_dis in disease_l:
                exact = entry
                break
    if exact is not None:
        return exact[language]

    if any(tok in disease_l for tok in ("bacteria", "canker", "xanthomonas")):
        if language == "hi":
            return "गीली पत्तियों के बीच काम करने से बचें और औजार साफ रखें।"
        if language == "te":
            return "తడి ఆకుల మధ్య పనిచేయకండి మరియు పనిముట్లను శుభ్రంగా ఉంచండి."
        return "Avoid working among wet plants and disinfect tools to limit bacterial spread."

    if any(tok in disease_l for tok in ("virus", "mosaic", "curl", "tungro", "rosette", "yellow leaf")):
        if language == "hi":
            return "कीट वाहकों की जांच करें और स्वस्थ पौधों को छूने से पहले हाथ साफ रखें।"
        if language == "te":
            return "రసం పీల్చే పురుగులను గమనించి, ఇతర మొక్కలను తాకే ముందు చేతులు శుభ్రం చేసుకోండి."
        return "Check for insect vectors and clean hands before touching healthy plants."

    if any(tok in disease_l for tok in ("mite", "thrip", "aphid", "borer", "jassid", "hopper", "caterpillar", "leaffolder", "pest")):
        if language == "hi":
            return "पत्तियों के नीचे कीटों की जांच करें और पहले गैर-रासायनिक नियंत्रण अपनाएं।"
        if language == "te":
            return "ఆకుల కింద పురుగులను పరిశీలించి ముందుగా సహజ నివారణ పద్ధతులను పాటించండి."
        return "Inspect leaf undersides for pests and start with safe non-chemical control."

    if language == "hi":
        return f"प्रभावित {crop_clean or 'पौधे की'} पत्तियां हटाएं और पानी केवल जड़ के पास दें।"
    if language == "te":
        return f"దెబ్బతిన్న {crop_clean or 'మొక్క'} ఆకులను తొలగించి మొదలు వద్దనే నీరు పోయండి."
    return f"Remove affected {crop_clean or 'plant'} leaves and water at the soil base to keep foliage dry."


def _deterministic_concise_suggestion(
    crop_name: Optional[str],
    disease_name: Optional[str],
    status: str,
    language: Literal["en", "hi", "te"],
    confidence: Optional[float] = None,
) -> str:
    crop_clean = (crop_name or "").strip()
    disease_clean = (disease_name or "").strip()
    crop_l = crop_clean.lower()
    disease_l = disease_clean.lower()

    if status == "healthy_detected":
        if crop_l == "tomato":
            if language == "hi":
                return "टमाटर की पत्तियों के निचले हिस्से की नियमित जांच करें, मिट्टी के पास संतुलित सिंचाई दें और निचली पीली पत्तियां साफ रखें।"
            if language == "te":
                return "టమాటా ఆకుల కింది భాగాన్ని తరచుగా పరిశీలించండి, నేల వద్ద సమతుల్యంగా నీరు పోయండి మరియు ఎండిన దిగువ ఆకులను శుభ్రం చేయండి."
            return "Inspect undersides of tomato leaves regularly, water evenly at the soil base, and keep lower foliage clean and well-spaced."
        if language == "hi":
            return f"नियमित रूप से {crop_clean or 'फसल'} की पत्तियों की निगरानी करें, संतुलित सिंचाई बनाए रखें और खेत में जल निकासी साफ रखें।"
        if language == "te":
            return f"{crop_clean or 'పంట'} ఆకులను క్రమం తప్పకుండా పరిశీలిస్తూ, సమతుల్య నీటిపారుదల మరియు మంచి నీటి పారుదల కొనసాగించండి."
        return f"Keep monitoring {crop_clean or 'your crop'} foliage regularly, maintain balanced soil-level watering, and keep drainage clear."

    if status == "plant_identification_uncertain":
        if language == "hi":
            return "पौधे की स्पष्ट पहचान नहीं हो सकी। कृपया अच्छी रोशनी में पत्ती की साफ फोटो दोबारा अपलोड करें या स्थानीय कृषि विज्ञान केंद्र से सलाह लें।"
        if language == "te":
            return "మొక్క స్పష్టంగా గుర్తించబడలేదు. దయచేసి మంచి వెలుతురులో ఆకు యొక్క స్పష్టమైన ఫోటోను మళ్ళీ అప్‌లోడ్ చేయండి లేదా స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
        return "Plant could not be identified clearly. Upload a sharper, well-lit close-up of the leaf or consult a local KVK."

    if status == "unsupported_crop":
        if language == "hi":
            return f"{crop_clean or 'यह फसल'} अभी रोग जांच के लिए समर्थित नहीं है। सटीक जांच और सलाह के लिए स्थानीय कृषि विज्ञान केंद्र से संपर्क करें।"
        if language == "te":
            return f"{crop_clean or 'ఈ పంట'} ప్రస్తుతం తెగులు గుర్తింపుకు మద్దతు లేదు. ఖచ్చితమైన పరీక్ష మరియు సలహా కోసం స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
        return f"{crop_clean or 'This crop'} is not currently supported for disease detection. Consult your local KVK for diagnosis and advice."

    if status == "uncertain_disease":
        crop_label = crop_clean or (
            "पौधे" if language == "hi" else ("మొక్క" if language == "te" else "crop")
        )
        conf_note_en = f" ({round(confidence * 100)}% visual score)" if confidence is not None else ""
        conf_note_hi = f" ({round(confidence * 100)}% अनुमानित दृश्य स्कोर)" if confidence is not None else ""
        conf_note_te = f" ({round(confidence * 100)}% ప్రాథమిక దృశ్య స్కోరు)" if confidence is not None else ""
        hint = _uncertain_symptom_check_hint(disease_l, language)
        if language == "hi":
            poss = f"संभावित संकेत '{disease_clean}'{conf_note_hi} जैसा लग रहा है, लेकिन " if disease_clean else ""
            return (
                f"यह जांच अभी अनिश्चित है — {poss}रोग की पुष्टि नहीं हुई है, क्योंकि फोटो से समान लक्षणों में अंतर साफ नहीं दिखा। "
                f"{hint} बेहतर जांच के लिए दिन की प्राकृतिक रोशनी में प्रभावित पत्ती के ऊपर और नीचे की साफ, नजदीकी फोटो दोबारा लें। "
                f"तब तक ऊपर से पानी देने से बचें, हाथ व औजार साफ रखें, बिना पुष्टि के कोई रासायनिक स्प्रे न करें और स्थानीय कृषि विज्ञान केंद्र से जांच करवाएं।"
            )
        if language == "te":
            poss = f"'{disease_clean}'{conf_note_te} వంటి సంకేతం కనిపించినప్పటికీ, " if disease_clean else ""
            return (
                f"ఈ ప్రాథమిక పరిశీలన అనిశ్చితంగా ఉంది — {poss}తెగులు నిర్ధారణ కాలేదు, ఎందుకంటే ఫోటో ఆధారంగా ఒకే రకమైన లక్షణాల మధ్య స్పష్టమైన తేడా కనిపించలేదు. "
                f"{hint} స్పష్టమైన ఫలితం కోసం పగటి వెలుతురులో దెబ్బతిన్న ఆకు పైభాగం మరియు కింది భాగాన్ని దగ్గరగా, మసక లేకుండా మళ్ళీ ఫోటో తీసి అప్‌లోడ్ చేయండి. "
                f"ఈ లోపు ఆకులపై నుంచి నీరు పోయకండి, చేతులు మరియు పనిముట్లు శుభ్రంగా ఉంచండి, నిర్ధారణ లేకుండా మందులు వాడకండి మరియు స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
            )
        poss = f"it resembles '{disease_clean}'{conf_note_en}, but " if disease_clean else ""
        return (
            f"This screening is uncertain — {poss}no disease is confirmed because similar leaf issues look alike in a single photo. "
            f"{hint} For a clearer check, retake a sharp, well-lit close-up photo in natural daylight showing both upper and lower leaf surfaces. "
            f"In the meantime, water at the soil base, keep hands and tools clean, avoid applying any pesticide without confirmation, and consult your local KVK or agricultural officer before treatment."
        )

    # 1. Exact crop + disease curated safe guidance
    exact = _SPECIFIC_FALLBACK_GUIDANCE.get((crop_l, disease_l))
    if exact is None:
        for (k_crop, k_dis), entry in _SPECIFIC_FALLBACK_GUIDANCE.items():
            if crop_l == k_crop and k_dis in disease_l:
                exact = entry
                break
    if exact is not None:
        return exact[language]

    # 2. Pathogen-class specific fallback (never generic boilerplate)
    if any(tok in disease_l for tok in ("bacteria", "canker", "xanthomonas")):
        if language == "hi":
            return "पत्तियां गीली होने पर खेत में काम करने और औजारों से रोग फैलने से बचें। संक्रमित अवशेष हटाएं, स्वच्छ बीज व फसल-चक्र अपनाएं और पुष्टि के लिए स्थानीय कृषि विज्ञान केंद्र से सलाह लें।"
        if language == "te":
            return "ఆకులు తడిగా ఉన్నప్పుడు పొలంలో పనిచేయడం మరియు పనిముట్ల ద్వారా వ్యాప్తి కలగకుండా జాగ్రత్త పడండి. దెబ్బతిన్న అవశేషాలను తొలగించి, శుభ్రమైన విత్తనాలు వాడి, స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
        return "Avoid working among wet plants and clean tools to reduce bacterial spread. Remove infected debris, plan for clean seed and crop rotation, and consult a local KVK to confirm management."

    if any(tok in disease_l for tok in ("virus", "mosaic", "curl", "tungro", "rosette", "yellow leaf")):
        if language == "hi":
            return "वायरस जैसे लक्षणों वाले पौधों पर कीट वाहकों की जांच करें और यदि वे सीमित हों तो गंभीर रूप से प्रभावित पौधों को अलग हटा दें। स्वस्थ पौधों को छूने से पहले हाथ धोएं और स्थानीय कृषि विज्ञान केंद्र से पुष्टि कराएं।"
        if language == "te":
            return "వైరస్ వంటి లక్షణాలు ఉన్న మొక్కలపై రసం పీల్చే పురుగులను గమనించి, తీవ్రంగా దెబ్బతిన్న మొక్కలను జాగ్రత్తగా తొలగించండి. ఇతర మొక్కలను తాకే ముందు చేతులు కడుక్కుని, స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
        return "Inspect for insect vectors around affected plants and carefully rogue out severely infected plants if limited. Clean hands before handling healthy plants and confirm with a local KVK."

    if any(tok in disease_l for tok in ("mite", "thrip", "aphid", "borer", "jassid", "hopper", "caterpillar", "leaffolder", "pest")):
        if language == "hi":
            return "पत्तियों के निचले हिस्से पर कीटों की संख्या की जांच करें और पहले यांत्रिक या जैविक नियंत्रण व खेत की सफाई पर ध्यान दें। यदि नुकसान बढ़ रहा हो तो स्थानीय कृषि विज्ञान केंद्र से सुरक्षित उपचार पूछें।"
        if language == "te":
            return "ఆకుల కింది భాగంలో పురుగుల సంఖ్యను పరిశీలించి, ముందుగా పొలం పరిశుభ్రత మరియు యాంత్రిక/జీవ పద్ధతులకు ప్రాధాన్యత ఇవ్వండి. నష్టం పెరుగుతుంటే సురక్షిత నివారణ కోసం స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
        return "Check leaf undersides for pest activity and prioritize field sanitation and gentle non-chemical control first. Consult a local KVK for safe targeted options if damage is increasing."

    if language == "hi":
        return f"प्रभावित {crop_clean or 'पौधे की'} पत्तियों को सावधानी से हटाकर खेत साफ रखें और पानी सीधे जड़ के पास दें। हवा का बहाव बनाए रखें, फसल-चक्र अपनाएं और आगे की कार्रवाई के लिए स्थानीय कृषि विज्ञान केंद्र से सलाह लें।"
    if language == "te":
        return f"దెబ్బతిన్న {crop_clean or 'మొక్క'} ఆకులను జాగ్రత్తగా తొలగించి, ఆకులు తడవకుండా మొదలు వద్దనే నీరు పోయండి. గాలి ప్రసరణ మెరుగుపరిచి, పంట మార్పిడి పాటిస్తూ, తదుపరి సూచనల కోసం స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి."
    return f"Carefully remove affected {crop_clean or 'plant'} leaves, keep foliage dry by watering at the base, and maintain good spacing for airflow. Rotate crops next season and consult a local KVK before applying any treatment."


class DiseaseDetectionService:
    """
    Two-stage plant-conditioned disease and pest analysis service:
      1. Identify the plant species with BioCLIP and require ready_for_disease_detection=True.
      2. Confirm the verified crop has a trained disease head, enforce crop-tier thresholds & OOD gates.
      3. Generate 8 structured farmer sections with live local weather (or explicit unavailable notice)
         + optional Groq explanation in English, Hindi, or Telugu.
    """

    def __init__(
        self,
        plant_identification_service: PlantIdentificationService,
        disease_classifier: BaseDiseaseClassifier | None = None,
        chat_service: GroqChatService | None = None,
        weather_service: WeatherService | None = None,
        confidence_threshold: float | None = None,
        min_margin: float | None = None,
    ) -> None:
        self.plant_identification_service = plant_identification_service
        self.disease_classifier = disease_classifier or TorchvisionDiseaseClassifier()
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
        sections = _build_8_section_baseline(
            crop_name=crop_name,
            support_tier=support_tier,
            disease_name=disease_name,
            status=status,
            language=language,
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
                    f"Crop: {crop_name} (Visual Symptom Screening — no trained EfficientNet-B0 head exists for {crop_name}). "
                    f"BioCLIP zero-shot visual symptom cues from the photo: {cue_summary}. "
                    + (f"Farmer reported symptoms: {observed_symptoms}. " if observed_symptoms else "")
                    + f"Offer simple preventive guidance matching these cues. "
                    f"Do NOT claim an EfficientNet-B0 disease classification or invent citations or pesticide dosages."
                )

            weather_line = (
                sections.weather_observations
                if weather.available
                else "Weather information unavailable."
            )

            chat_prompt = (
                f"{status_line}\n"
                f"Weather context: {weather_line}\n"
                f"Task: {lang_instruction} Return ONLY a valid JSON object (no markdown outside JSON) with exact keys:\n"
                f'{{\n'
                f'  "observed_symptoms": "...",\n'
                f'  "contributing_factors": "...",\n'
                f'  "preventive_measures": "...",\n'
                f'  "recommended_next_steps": "...",\n'
                f'  "expert_consultation": "..."\n'
                f'}}\n\n'
                f"Safety Rules:\n"
                f"- observed_symptoms: Clearly note single-photo visual screening limits.\n"
                f"- contributing_factors: Mention possible factors cautiously (never confirmed causes).\n"
                f"- preventive_measures: Sanitation, crop rotation, spacing, drainage, clean seed.\n"
                f"- recommended_next_steps: Clear numbered sequence prioritizing non-chemical practices; do NOT invent pesticides, dosages, or citations.\n"
                f"- expert_consultation: Recommend KVK / agricultural officer confirmation."
            )
            try:
                ai_res = await self.chat_service.generate_chat_reply(
                    message=chat_prompt,
                    language=language,
                    max_completion_tokens=4096,
                    concise=False,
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
                    base_summary = ai_res.reply or _format_summary_from_8_sections(sections, language)
                ai_used = True
                ai_model = ai_res.model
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
            rag_grounded=False,
            insufficient_evidence=False,
            knowledge_base_status="disabled",
            structured_sections=sections,
            sources=[],
            retrieved_excerpts=[],
            ai_explanation_used=ai_used,
            ai_model=ai_model,
        )

    async def _generate_concise_suggestion(
        self,
        *,
        crop_name: Optional[str],
        disease_name: Optional[str],
        status: str,
        language: Literal["en", "hi", "te"],
        confidence: Optional[float],
        explain_with_ai: bool,
    ) -> tuple[str, bool, Optional[str]]:
        fallback = _deterministic_concise_suggestion(
            crop_name, disease_name, status, language, confidence=confidence
        )
        if not explain_with_ai or self.chat_service is None or status not in {"detected", "healthy_detected", "uncertain_disease"}:
            return fallback, False, None

        lang_map = {
            "en": "simple, clear English (no Hindi or Telugu words)",
            "hi": "simple, natural Hindi using ONLY Devanagari script (do NOT mix English words; write कृषि विज्ञान केंद्र instead of KVK)",
            "te": "simple, natural Telugu using ONLY Telugu script (do NOT mix English words; write కృషి విజ్ఞాన కేంద్రం instead of KVK)",
        }
        target_lang = lang_map.get(language, lang_map["en"])
        if status == "uncertain_disease":
            conf_pct = f"{round(confidence * 100)}%" if confidence is not None else "low"
            cond_line = (
                f"Low-confidence visual cue (NOT confirmed): {disease_name} ({conf_pct} score)."
                if disease_name
                else f"Low-confidence visual result (NOT confirmed, {conf_pct} score)."
            )
            prompt = (
                f"Crop: {crop_name}\n"
                f"{cond_line}\n"
                f"Language: {target_lang}.\n\n"
                f"Write 3 to 4 short, warm, farmer-friendly plain-text sentences for this UNCERTAIN screening:\n"
                f"1. Clearly say the result is uncertain and NOT a confirmed diagnosis because similar leaf issues look alike.\n"
                f"2. Tell the farmer what specific leaf symptoms to inspect on {crop_name} relevant to '{disease_name or 'leaf stress'}' (do not claim it is confirmed).\n"
                f"3. Suggest taking a sharper close-up photo in natural daylight (upper and lower leaf surfaces).\n"
                f"4. Give safe general care precautions (soil-level watering, clean hands/tools, no chemical spray before verification) and advise consulting a local agricultural expert / KVK before any treatment.\n\n"
                f"Strict rules:\n"
                f"- NEVER present {disease_name or 'any disease'} as confirmed.\n"
                f"- NEVER recommend any pesticide, fungicide, chemical name, dosage, or spray schedule.\n"
                f"- Be anatomically accurate for {crop_name}.\n"
                f"- Write strictly in the requested language with NO English words mixed into Hindi/Telugu.\n"
                f"- Plain text only (no bullets, no numbering, no markdown, no preamble)."
            )
            max_chars = 780
        elif status == "healthy_detected":
            prompt = (
                f"Crop: {crop_name}\n"
                f"Screening result: Healthy leaf (preliminary visual check).\n"
                f"Language: {target_lang}.\n\n"
                f"Write 1 to 2 short, practical sentences specifically for keeping {crop_name} healthy "
                f"(what to inspect regularly, proper watering style for {crop_name}, and one simple preventive habit).\n"
                f"Rules:\n"
                f"- Do NOT mention any disease treatment since the plant appears healthy.\n"
                f"- Write strictly in the requested language with NO English words mixed into Hindi/Telugu.\n"
                f"- Plain text only (no bullets, no markdown, no headings, no preamble).\n"
                f"- Never invent fertilizer/chemical dosages or citations."
            )
            max_chars = 600
        else:
            conf_pct = f"{round(confidence * 100)}%" if confidence is not None else "moderate"
            low_conf_note = (
                " Because confidence is below 75%, advise confirming the diagnosis with a local agricultural expert before acting strongly."
                if confidence is not None and confidence < 0.75
                else " Remind the farmer to consult a local agricultural expert before applying any chemical treatment or if it spreads."
            )
            prompt = (
                f"Crop: {crop_name}\n"
                f"Possible condition: {disease_name} (preliminary visual confidence: {conf_pct}; NOT lab-confirmed).\n"
                f"Language: {target_lang}.\n\n"
                f"Write EXACTLY 2 short, practical, actionable sentences specifically for {disease_name} on {crop_name}:\n"
                f"- Sentence 1: The most important immediate step the farmer should take next for THIS exact crop and condition.\n"
                f"- Sentence 2: One key preventive practice specific to how {disease_name} spreads or persists in {crop_name}.{low_conf_note}\n\n"
                f"Strict rules:\n"
                f"- Be anatomically accurate for {crop_name} (for example, do NOT mention fruits on potato, maize, cotton, wheat, or sugarcane).\n"
                f"- Do NOT give generic advice unrelated to {disease_name} on {crop_name}.\n"
                f"- Do NOT just repeat the disease name without actionable steps.\n"
                f"- Do NOT invent symptoms, disease causes, pesticide brand names, chemical names, dosages, or application schedules.\n"
                f"- Do NOT recommend frequent watering schedules like 'twice a day'.\n"
                f"- Write strictly in the requested language with NO English words mixed into Hindi/Telugu.\n"
                f"- Plain text only (no bullets, no numbering, no markdown, no headings, no preamble)."
            )
            max_chars = 600
        try:
            # concise=False prevents groq_service from wrapping the prompt in a conflicting chat template.
            res = await self.chat_service.generate_chat_reply(
                message=prompt,
                language=language,
                max_completion_tokens=1024 if status == "uncertain_disease" else 750,
                concise=False,
            )
            cleaned = " ".join((res.reply or "").split()).strip()
            if cleaned and len(cleaned) <= max_chars:
                return cleaned, True, res.model
        except GroqServiceError as exc:
            logger.warning("Groq concise suggestion fallback (%s): %s", exc.error_code, exc.message)
        return fallback, False, None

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
        is_lightweight_pipeline = bool(getattr(self.disease_classifier, "is_lightweight", False))
        identified_crop = (
            plant_result.predicted_plant.plant_name
            if plant_result.predicted_plant is not None
            else None
        )
        crop_identification_source: Literal["bioclip", "farmer_confirmed"] = "bioclip"
        bioclip_verified = bool(plant_result.ready_for_disease_detection and identified_crop is not None)

        # Skip optional external weather fetch in lightweight mode to minimize latency & memory.
        weather = (
            WeatherSnapshot(available=False, status="unavailable", message="Skipped in lightweight mode.")
            if is_lightweight_pipeline
            else await self._safe_get_weather(latitude, longitude, location_name)
        )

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
                suggestion_txt = _deterministic_concise_suggestion(
                    identified_crop, None, "plant_identification_uncertain", language
                )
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
                    quick_recommendation=_build_quick_recommendation(
                        identified_crop, None, "plant_identification_uncertain", language
                    ),
                    concise_suggestion=suggestion_txt,
                    message=suggestion_txt,
                )

            identified_crop = normalized_confirmed
            crop_identification_source = "farmer_confirmed"
            bioclip_verified = False

        # 4. Lazily load and require loaded disease classifier weights
        if not self.disease_classifier.is_loaded:
            can_load_in_current_mode = (not is_low_memory_mode()) or is_lightweight_pipeline
            if can_load_in_current_mode and disease_model_info.load_error is None:
                self.disease_classifier.load()
                disease_model_info = self.disease_classifier.get_model_info()

        if not self.disease_classifier.is_loaded:
            raise DiseaseModelNotReadyError(
                message=(
                    disease_model_info.load_error
                    or (
                        "Heavy disease classification model (EfficientNet-B0) is disabled in "
                        "low-memory mode (LOW_MEMORY_MODE=true). Use the lightweight MobileNetV3-Small ONNX model."
                        if is_low_memory_mode() and not is_lightweight_pipeline
                        else "Disease classifier weights are not loaded."
                    )
                ),
                model_info=disease_model_info,
                image_metadata=validated.metadata,
                plant_identification=plant_result,
                identified_crop=identified_crop,
            )

        # Free heavy BioCLIP before EfficientNet-B0 inference ONLY for trained crops;
        # lightweight ONNX sessions stay warm (only ~3.7 MB) to avoid reload overhead.
        resolve_fn = getattr(self.disease_classifier, "resolve_supported_crop", None)
        is_trained_crop = (
            resolve_fn(identified_crop) is not None if callable(resolve_fn) else True
        )
        if is_trained_crop and not is_lightweight_pipeline:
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
        except (UnsupportedCropForDiseaseError, LightweightUnsupportedCropError):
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

            concise_unsup = _deterministic_concise_suggestion(
                identified_crop, None, "unsupported_crop", language
            )
            guidance = (
                DiseaseGuidanceSummary(
                    summary=concise_unsup,
                    language=language,
                    rag_grounded=False,
                    insufficient_evidence=False,
                    knowledge_base_status="disabled",
                    structured_sections=None,
                    sources=[],
                    retrieved_excerpts=[],
                    ai_explanation_used=False,
                    ai_model=None,
                )
                if is_lightweight_pipeline and include_guidance
                else (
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
                    f"zero-shot BioCLIP visual cues are used for this general {identified_crop} advisory."
                ),
                plant_part_hint=plant_part,
                image_metadata=validated.metadata,
                image_quality=plant_result.image_quality,
                images_analyzed_count=plant_result.images_analyzed_count,
                plant_identification=plant_result,
                model_info=disease_model_info,
                weather=weather,
                agricultural_guidance=guidance,
                quick_recommendation=_build_quick_recommendation(
                    identified_crop, None, "unsupported_crop", language
                ),
                concise_suggestion=concise_unsup,
                message=(
                    f"Unsupported crop ({identified_crop}): {concise_unsup}"
                    if is_lightweight_pipeline
                    else (
                        f"Zero-Shot Visual Screening Advisory generated for {identified_crop} "
                        f"({'farmer-confirmed' if not bioclip_verified else 'BioCLIP-identified'}).{top_cue_note}"
                    )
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

        if is_lightweight_pipeline:
            concise_txt, ai_used_lw, ai_model_lw = await self._generate_concise_suggestion(
                crop_name=identified_crop,
                disease_name=top.disease_name if final_status in {"detected", "uncertain_disease"} else None,
                status=final_status,
                language=language,
                confidence=top.confidence if final_status in {"detected", "uncertain_disease"} else None,
                explain_with_ai=explain_with_ai,
            )
            guidance = (
                DiseaseGuidanceSummary(
                    summary=concise_txt,
                    language=language,
                    rag_grounded=False,
                    insufficient_evidence=False,
                    knowledge_base_status="disabled",
                    structured_sections=None,
                    sources=[],
                    retrieved_excerpts=[],
                    ai_explanation_used=ai_used_lw,
                    ai_model=ai_model_lw,
                )
                if include_guidance
                else None
            )
        else:
            concise_txt = _deterministic_concise_suggestion(
                identified_crop,
                top.disease_name if final_status in {"detected", "uncertain_disease"} else None,
                final_status,
                language,
                confidence=top.confidence if final_status in {"detected", "uncertain_disease"} else None,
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

        quick_rec = _build_quick_recommendation(
            identified_crop,
            top.disease_name if final_status in {"detected", "uncertain_disease"} else None,
            final_status,
            language,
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
            quick_recommendation=quick_rec,
            concise_suggestion=concise_txt,
            message=msg,
        )
