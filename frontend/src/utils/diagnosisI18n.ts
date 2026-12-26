import type { StructuredDiseaseGuidance, SupportedLanguage } from '../types/api'

export interface DiagnosisUiStrings {
  languageName: string
  reportHeading: string
  uncertaintyBannerTitle: string
  switchWholePlantBtn: string
  uploadClearerBtn: string
  uploadedPhotoLabel: string
  selectedLanguageLabel: string
  listenLabel: string
  stopLabel: string
  pauseLabel: string
  resumeLabel: string
  weatherUnavailableBadge: string
  insufficientEvidenceBanner: string
  followUpHeading: string
  followUpPlaceholder: string
  followUpSend: string
  followUpHint: string
  followUpPrompts: string[]
  sectionTitles: Record<keyof StructuredDiseaseGuidance, string>
  reasonDescriptions: Record<string, string>
}

export const DIAGNOSIS_I18N: Record<SupportedLanguage, DiagnosisUiStrings> = {
  en: {
    languageName: 'English',
    reportHeading: 'Complete 8-Section Smart Farming Diagnosis Report',
    uncertaintyBannerTitle: 'Disease detection is locked because plant species identification is not yet certain',
    switchWholePlantBtn: 'Retry as Whole Plant View',
    uploadClearerBtn: 'Upload Clearer Photo',
    uploadedPhotoLabel: 'Uploaded Crop Photo',
    selectedLanguageLabel: 'Language',
    listenLabel: 'Listen to Full 8-Section Report',
    stopLabel: 'Stop Audio',
    pauseLabel: 'Pause',
    resumeLabel: 'Resume',
    weatherUnavailableBadge: 'Weather information unavailable',
    insufficientEvidenceBanner:
      'Insufficient matching official NIPHM guidance was found for this exact condition. Treat non-chemical guidance below cautiously and verify with your local KVK.',
    followUpHeading: 'Ask a Follow-up Question About This Diagnosis',
    followUpPlaceholder: 'Ask about symptoms, preventive care, or next steps in English…',
    followUpSend: 'Ask Assistant',
    followUpHint: 'Replies use the 82-manual NIPHM RAG index in English and never invent chemical dosages.',
    followUpPrompts: [
      'What early field symptoms distinguish this disease from similar spots?',
      'Which cultural and biological controls are safest first steps?',
      'When should I contact a KVK or agricultural officer?',
    ],
    sectionTitles: {
      crop_name: 'Section 1: Crop Name',
      observed_symptoms: 'Section 2: Observed Symptoms',
      possible_disease: 'Section 3: Possible Disease or Problem',
      contributing_factors: 'Section 4: Possible Contributing Factors',
      weather_observations: 'Section 5: Weather-Related Observations',
      preventive_measures: 'Section 6: Preventive Measures',
      recommended_next_steps: 'Section 7: Recommended Next Steps',
      expert_consultation: 'Section 8: Expert Consultation Advice',
    },
    reasonDescriptions: {
      below_min_similarity_margin:
        'Lookalike crop species scored closely against the top match. Try showing more of the whole plant (stem, leaves, fruit/flower).',
      below_min_raw_similarity:
        'Visual similarity to supported crop references was low. Retake in bright daylight with sharper focus on foliage.',
      below_confidence_threshold:
        'Relative species score fell below the 70% verification gate. Please upload a clearer photo.',
      out_of_catalog_or_background_anchor_matched:
        'Photo resembles a non-crop background, weeds, or blur. Frame the crop leaf/plant clearly.',
    },
  },
  hi: {
    languageName: 'हिन्दी (Hindi)',
    reportHeading: 'पूर्ण 8-खंड स्मार्ट कृषि निदान रिपोर्ट',
    uncertaintyBannerTitle: 'पौधे की पहचान अभी पूरी तरह सुनिश्चित न होने के कारण रोग जांच रोकी गई है',
    switchWholePlantBtn: 'पूरे पौधे (Whole Plant) के रूप में फिर जांचें',
    uploadClearerBtn: 'स्पष्ट फोटो अपलोड करें',
    uploadedPhotoLabel: 'अपलोड की गई फसल फोटो',
    selectedLanguageLabel: 'भाषा',
    listenLabel: 'पूरी 8-खंड रिपोर्ट सुनें (ऑडियो)',
    stopLabel: 'ऑडियो रोकें',
    pauseLabel: 'रोकें',
    resumeLabel: 'जारी रखें',
    weatherUnavailableBadge: 'मौसम की जानकारी उपलब्ध नहीं है',
    insufficientEvidenceBanner:
      'इस समस्या के लिए पर्याप्त आधिकारिक NIPHM दस्तावेज़ नहीं मिले। बिना स्थानीय KVK की सलाह के रासायनिक दवा या खुराक का उपयोग न करें।',
    followUpHeading: 'इस जांच के बारे में आगे का प्रश्न पूछें',
    followUpPlaceholder: 'लक्षण, जैविक उपाय या अगले कदम हिन्दी में पूछें…',
    followUpSend: 'प्रश्न पूछें',
    followUpHint: 'उत्तर 82 आधिकारिक NIPHM मैनुअल पर आधारित होंगे और बिना प्रमाण के रसायन नहीं सुझाए जाएंगे।',
    followUpPrompts: [
      'खेत में इस रोग के शुरुआती लक्षण कैसे पहचानें?',
      'सबसे पहले कौन-से गैर-रासायनिक और जैविक उपाय सुरक्षित हैं?',
      'मुझे कृषि विज्ञान केंद्र (KVK) से कब संपर्क करना चाहिए?',
    ],
    sectionTitles: {
      crop_name: 'खंड 1: फसल का नाम',
      observed_symptoms: 'खंड 2: देखे गए लक्षण',
      possible_disease: 'खंड 3: संभावित रोग या समस्या',
      contributing_factors: 'खंड 4: संभावित सहायक कारक',
      weather_observations: 'खंड 5: मौसम संबंधी अवलोकन',
      preventive_measures: 'खंड 6: रोकथाम के उपाय',
      recommended_next_steps: 'खंड 7: अनुशंसित अगले कदम',
      expert_consultation: 'खंड 8: विशेषज्ञ परामर्श सलाह',
    },
    reasonDescriptions: {
      below_min_similarity_margin:
        'मिलती-जुलती फसलों के बीच अंतर बहुत कम है। कृपया पूरे पौधे (पत्ती, तना, फल/फूल) की स्पष्ट फोटो लें।',
      below_min_raw_similarity:
        'पौधे का दृश्य मिलान कम है। कृपया दिन की रोशनी में स्पष्ट व फोकस फोटो अपलोड करें।',
      below_confidence_threshold:
        'फसल पहचान स्कोर 70% सत्यापन सीमा से कम रहा। कृपया बेहतर फोटो अपलोड करें।',
      out_of_catalog_or_background_anchor_matched:
        'फोटो में पृष्ठभूमि, खरपतवार या धुंधलापन अधिक दिख रहा है। फसल को केंद्र में रखकर साफ फोटो लें।',
    },
  },
  te: {
    languageName: 'తెలుగు (Telugu)',
    reportHeading: 'పూర్తి 8-విభాగాల స్మార్ట్ వ్యవసాయ నివేదిక',
    uncertaintyBannerTitle: 'పంట గుర్తింపు ఇంకా పూర్తిగా ఖచ్చితంగా లేనందున తెగులు నిర్ధారణ తాత్కాలికంగా నిలిపివేయబడింది',
    switchWholePlantBtn: 'మొత్తం మొక్క (Whole Plant) గా మళ్ళీ పరీక్షించండి',
    uploadClearerBtn: 'స్పష్టమైన ఫోటో అప్‌లోడ్ చేయండి',
    uploadedPhotoLabel: 'అప్‌లోడ్ చేసిన పంట ఫోటో',
    selectedLanguageLabel: 'భాష',
    listenLabel: 'పూర్తి 8-విభాగాల నివేదిక వినండి',
    stopLabel: 'ఆడియో ఆపండి',
    pauseLabel: 'పాజ్',
    resumeLabel: 'కొనసాగించండి',
    weatherUnavailableBadge: 'వాతావరణ సమాచారం అందుబాటులో లేదు',
    insufficientEvidenceBanner:
      'ఈ సమస్యకు సంబంధించిన తగిన అధికారిక NIPHM ఆధారాలు లభించలేదు. KVK అధికారి సలహా లేకుండా రసాయన మందులు వాడకండి.',
    followUpHeading: 'ఈ నిర్ధారణపై తదుపరి ప్రశ్న అడగండి',
    followUpPlaceholder: 'లక్షణాలు, నివారణ పద్ధతులు లేదా తదుపరి చర్యల గురించి తెలుగులో అడగండి…',
    followUpSend: 'ప్రశ్న అడగండి',
    followUpHint: 'సమాధానాలు 82 NIPHM పత్రాల ఆధారంగా తెలుగులో వస్తాయి; నిర్ధారించని రసాయన మోతాదులు ఇవ్వబడవు.',
    followUpPrompts: [
      'పొలంలో ఈ తెగులు ప్రారంభ లక్షణాలను ఎలా గుర్తించాలి?',
      'మొదటగా పాటించాల్సిన సురక్షితమైన సహజ మరియు జీవ నియంత్రణ పద్ధతులు ఏవి?',
      'నేను ఎప్పుడు KVK లేదా వ్యవసాయ అధికారిని సంప్రదించాలి?',
    ],
    sectionTitles: {
      crop_name: 'విభాగం 1: పంట పేరు',
      observed_symptoms: 'విభాగం 2: గమనించిన లక్షణాలు',
      possible_disease: 'విభాగం 3: సంభావ్య తెగులు లేదా సమస్య',
      contributing_factors: 'విభాగం 4: దోహదపడే సంభావ్య కారకాలు',
      weather_observations: 'విభాగం 5: వాతావరణ సంబంధిత పరిశీలనలు',
      preventive_measures: 'విభాగం 6: నివారణ చర్యలు',
      recommended_next_steps: 'విభాగం 7: తదుపరి సూచించిన చర్యలు',
      expert_consultation: 'విభాగం 8: నిపుణుల సలహా',
    },
    reasonDescriptions: {
      below_min_similarity_margin:
        'సమీప పంటల మధ్య పోలిక దగ్గరగా ఉంది. దయచేసి మొత్తం మొక్క లేదా ఆకు స్పష్టంగా కనిపించే ఫోటో అప్‌లోడ్ చేయండి.',
      below_min_raw_similarity:
        'సహజ పంట ఆధారాలతో పోలిక తక్కువగా ఉంది. దయచేసి పగటి వెలుతురులో స్పష్టమైన ఫోటో తీయండి.',
      below_confidence_threshold:
        'పంట గుర్తింపు స్కోరు 70% ప్రమాణం కంటే తక్కువగా ఉంది. దయచేసి మరొక స్పష్టమైన ఫోటో అప్‌లోడ్ చేయండి.',
      out_of_catalog_or_background_anchor_matched:
        'ఫోటో మసకగా లేదా నేపథ్యం/కలుపు మొక్కల వలె కనిపిస్తోంది. పంట ఆకును స్పష్టంగా ఫ్రేమ్ చేయండి.',
    },
  },
}
