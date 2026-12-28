import type { SupportedLanguage } from '../types/api'

export interface UiTranslations {
  nav: {
    dashboard: string
    diagnose: string
    chat: string
    voice: string
    products: string
    farms: string
    settings: string
    signIn: string
    signUp: string
    signOut: string
    welcomeHome: string
  }
  welcome: {
    badge: string
    titlePrefix: string
    titleHighlight: string
    subtitle: string
    signInBtn: string
    createAccountBtn: string
    goDashboardBtn: string
  }
  quality: {
    good: string
    fair: string
    poor: string
    warnings: Record<string, string>
  }
  recovery: {
    uncertainTitle: string
    uncertainExplain: string
    multiPhotoHint: string
    addExtraPhoto: string
    retryWholePlant: string
    confirmCropTitle: string
    confirmCropWarning: string
    confirmCropBtn: string
    farmerConfirmedBadge: string
  }
  dashboard: {
    weatherTitle: string
    forecastLabel: string
    weatherUnavailable: string
    historyTitle: string
    historySubtitle: string
    emptyHistory: string
    openReport: string
    cropHealthOverview: string
  }
  errors: {
    network: string
    timeout: string
    unauthorized: string
    diagnosisUnavailable: string
    generic: string
  }
}

export const UI_TEXT: Record<SupportedLanguage, UiTranslations> = {
  en: {
    nav: {
      dashboard: 'Dashboard',
      diagnose: 'Plant Diagnosis',
      chat: 'AI Assistant',
      voice: 'Voice Assistant',
      products: 'Products',
      farms: 'Farm Profile',
      settings: 'Settings',
      signIn: 'Sign In',
      signUp: 'Create Account',
      signOut: 'Sign Out',
      welcomeHome: 'Home',
    },
    welcome: {
      badge: 'KrishiMitra AI · Smart Farmer Assistant',
      titlePrefix: 'Smarter Farming Starts with ',
      titleHighlight: 'Trusted Crop Guidance.',
      subtitle:
        'Get clear farming advice, inspect local farm weather, browse verified agricultural products, and manage your farms in English, Telugu, or Hindi.',
      signInBtn: 'Sign In',
      createAccountBtn: 'Create Farmer Account',
      goDashboardBtn: 'Open My Farm Dashboard',
    },
    quality: {
      good: 'Photo Quality: Clear',
      fair: 'Photo Quality: Fair',
      poor: 'Photo Quality: Needs Retake',
      warnings: {
        image_blurry: 'Photo appears slightly blurry — hold steady and tap to focus.',
        lighting_too_dark: 'Lighting looks dim — take the photo in brighter natural daylight.',
        lighting_overexposed: 'Strong glare or overexposure may wash out leaf spots.',
        low_plant_visibility: 'Foliage fills only a small area — move closer to the affected plant.',
      },
    },
    recovery: {
      uncertainTitle: 'Crop species could not be confirmed automatically',
      uncertainExplain:
        'A close-up detached leaf can look similar across crops like Tomato, Potato, Chilli, and Eggplant. Disease screening stays locked until we have a clearer plant view or your confirmation.',
      multiPhotoHint:
        'Optionally attach another photo of the same plant (such as a whole plant or stem view) to improve automatic matching.',
      addExtraPhoto: 'Add Another Angle / Leaf Photo',
      retryWholePlant: 'Retry with Whole Plant View',
      confirmCropTitle: 'Do you recognize this crop?',
      confirmCropWarning:
        'Assisted screening only: If you select your crop below, disease screening will be labeled as Farmer-Confirmed (not AI species-verified). Always confirm with your local KVK officer.',
      confirmCropBtn: 'Run Assisted Disease Check',
      farmerConfirmedBadge: 'Farmer-Confirmed Crop (Not AI-Verified)',
    },
    dashboard: {
      weatherTitle: 'Live Farm Weather & Outlook',
      forecastLabel: 'Short-term outlook',
      weatherUnavailable: 'Weather information unavailable for this farm location right now.',
      historyTitle: 'Saved Diagnosis History',
      historySubtitle: 'Persisted safely in your farmer account database',
      emptyHistory: 'No saved plant diagnoses yet. Scan a crop leaf or plant to begin.',
      openReport: 'View Full 8-Section Report',
      cropHealthOverview: 'Crop Health Overview',
    },
    errors: {
      network: 'Could not reach the KrishiMitra AI server. Please check your connection and try again.',
      timeout: 'The request took too long to finish. Please try again in a moment.',
      unauthorized: 'Your session has expired. Please sign in again to continue.',
      diagnosisUnavailable:
        'Image-based plant diagnosis is temporarily unavailable right now. You can still view your saved diagnosis history and ask the AI Assistant for farming guidance.',
      generic: 'Something went wrong while completing this request. Please try again.',
    },
  },
  hi: {
    nav: {
      dashboard: 'डैशबोर्ड',
      diagnose: 'पौधा व रोग जांच',
      chat: 'AI सहायक',
      voice: 'वॉइस सहायक',
      products: 'उत्पाद',
      farms: 'खेत प्रोफ़ाइल',
      settings: 'सेटिंग्स',
      signIn: 'साइन इन',
      signUp: 'खाता बनाएं',
      signOut: 'साइन आउट',
      welcomeHome: 'होम',
    },
    welcome: {
      badge: 'कृषिमित्र AI · स्मार्ट किसान सहायक',
      titlePrefix: 'सही कृषि सलाह से शुरू होती है ',
      titleHighlight: 'बेहतर खेती।',
      subtitle:
        'अंग्रेज़ी, हिन्दी या तेलुगु में सरल कृषि सलाह पाएं, खेत का लाइव मौसम देखें, सत्यापित कृषि उत्पाद खोजें और अपनी फसल जानकारी सुरक्षित रखें।',
      signInBtn: 'साइन इन करें',
      createAccountBtn: 'नया किसान खाता बनाएं',
      goDashboardBtn: 'मेरा किसान डैशबोर्ड खोलें',
    },
    quality: {
      good: 'फोटो गुणवत्ता: स्पष्ट',
      fair: 'फोटो गुणवत्ता: सामान्य',
      poor: 'फोटो गुणवत्ता: दोबारा लें',
      warnings: {
        image_blurry: 'फोटो थोड़ी धुंधली दिख रही है — कैमरा स्थिर रखकर फोकस करें।',
        lighting_too_dark: 'रोशनी कम है — दिन की साफ रोशनी में फोटो लें।',
        lighting_overexposed: 'तेज़ चमक से पत्ती के धब्बे स्पष्ट नहीं दिख रहे हैं।',
        low_plant_visibility: 'फोटो में पौधे का हिस्सा बहुत कम दिख रहा है — थोड़ा पास से फोटो लें।',
      },
    },
    recovery: {
      uncertainTitle: 'फसल की प्रजाति स्वचालित रूप से पुष्ट नहीं हो सकी',
      uncertainExplain:
        'अकेली पत्ती टमाटर, आलू, मिर्च या बैंगन जैसी फसलों से मिलती-जुलती दिख सकती है। इसलिए स्पष्ट पुष्टि होने तक रोग जांच सुरक्षित रूप से रुकी हुई है।',
      multiPhotoHint:
        'बेहतर पहचान के लिए उसी पौधे की एक और फोटो (जैसे पूरा पौधा या तना) साथ में जोड़ें।',
      addExtraPhoto: 'एक और कोण / पत्ती फोटो जोड़ें',
      retryWholePlant: 'पूरे पौधे के रूप में फिर जांचें',
      confirmCropTitle: 'क्या आप इस फसल को पहचानते हैं?',
      confirmCropWarning:
        'सहायक जांच: यदि आप नीचे अपनी फसल चुनते हैं, तो परिणाम "किसान द्वारा पुष्ट" (AI द्वारा पुष्ट नहीं) माना जाएगा। कृपया KVK अधिकारी से भी पुष्टि करें।',
      confirmCropBtn: 'चुनी गई फसल से रोग जांच करें',
      farmerConfirmedBadge: 'किसान द्वारा पुष्ट फसल (AI पुष्ट नहीं)',
    },
    dashboard: {
      weatherTitle: 'खेत का लाइव मौसम और पूर्वानुमान',
      forecastLabel: 'आगामी मौसम संकेत',
      weatherUnavailable: 'इस समय खेत के स्थान का मौसम डेटा उपलब्ध नहीं है।',
      historyTitle: 'सहेजा गया रोग जांच इतिहास',
      historySubtitle: 'आपके किसान खाते में सुरक्षित रूप से सहेजा गया',
      emptyHistory: 'अभी कोई सहेजी गई जांच नहीं है। शुरू करने के लिए पौधे की फोटो अपलोड करें।',
      openReport: 'पूरी 8-भाग रिपोर्ट देखें',
      cropHealthOverview: 'फसल स्वास्थ्य सारांश',
    },
    errors: {
      network: 'कृषिमित्र AI सर्वर से संपर्क नहीं हो सका। कृपया कनेक्शन जांच कर पुनः प्रयास करें।',
      timeout: 'सर्वर से उत्तर आने में समय लग गया। कृपया थोड़ी देर बाद पुनः प्रयास करें।',
      unauthorized: 'आपका सत्र समाप्त हो गया है। कृपया दोबारा साइन इन करें।',
      diagnosisUnavailable:
        'फोटो-आधारित पौधा जांच अभी अस्थायी रूप से उपलब्ध नहीं है। आप अपना पुराना जांच इतिहास देख सकते हैं और AI सहायक से कृषि सलाह पूछ सकते हैं।',
      generic: 'अनुरोध पूरा करने में समस्या आई। कृपया पुनः प्रयास करें।',
    },
  },
  te: {
    nav: {
      dashboard: 'డ్యాష్‌బోర్డ్',
      diagnose: 'పంట & తెగులు పరీక్ష',
      chat: 'AI సహాయకుడు',
      voice: 'వాయిస్ సహాయకుడు',
      products: 'ఉత్పత్తులు',
      farms: 'పొలం వివరాలు',
      settings: 'సెట్టింగ్స్',
      signIn: 'సైన్ ఇన్',
      signUp: 'ఖాతా సృష్టించండి',
      signOut: 'సైన్ అవుట్',
      welcomeHome: 'హోమ్',
    },
    welcome: {
      badge: 'కృషిమిత్ర AI · స్మార్ట్ రైతు సహాయకుడు',
      titlePrefix: 'సరైన పంట సలహాతో ',
      titleHighlight: 'తెలివైన వ్యవసాయం.',
      subtitle:
        'తెలుగు, హిందీ లేదా ఆంగ్లంలో సులభమైన వ్యవసాయ సలహాలు పొందండి, పొలం వాతావరణాన్ని చూడండి, ధృవీకరించిన ఉత్పత్తులను పరిశీలించండి మరియు మీ పంట వివరాలను నిర్వహించండి.',
      signInBtn: 'సైన్ ఇన్ చేయండి',
      createAccountBtn: 'కొత్త రైతు ఖాతా తెరవండి',
      goDashboardBtn: 'నా పొలం డ్యాష్‌బోర్డ్ తెరవండి',
    },
    quality: {
      good: 'ఫోటో నాణ్యత: స్పష్టం',
      fair: 'ఫోటో నాణ్యత: మధ్యస్థం',
      poor: 'ఫోటో నాణ్యత: మళ్లీ తీయండి',
      warnings: {
        image_blurry: 'ఫోటో కొద్దిగా మసకగా ఉంది — ఫోన్ కదలకుండా పట్టుకుని ఫోకస్ చేయండి.',
        lighting_too_dark: 'వెలుతురు తక్కువగా ఉంది — పగటి వెలుగులో స్పష్టంగా తీయండి.',
        lighting_overexposed: 'ఎక్కువ కాంతి వలన ఆకు మచ్చలు సరిగ్గా కనిపించడం లేదు.',
        low_plant_visibility: 'ఫోటోలో మొక్క భాగం తక్కువగా ఉంది — ఆకుకు దగ్గరగా తీయండి.',
      },
    },
    recovery: {
      uncertainTitle: 'పంట రకాన్ని స్వయంచాలకంగా నిర్ధారించలేకపోయాము',
      uncertainExplain:
        'విడిగా తీసిన ఆకు టమాటా, బంగాళాదుంప, మిరప లేదా వంగ వంటి పంటలతో పోలి ఉండవచ్చు. స్పష్టమైన నిర్ధారణ వచ్చేవరకు తెగులు పరీక్ష సురక్షితంగా ఆపబడింది.',
      multiPhotoHint:
        'మంచి ఫలితం కోసం అదే మొక్కకు సంబంధించిన మరో ఫోటో (పూర్తి మొక్క లేదా కాండం) కూడా జతచేయండి.',
      addExtraPhoto: 'మరో కోణం / ఆకు ఫోటో జతచేయండి',
      retryWholePlant: 'పూర్తి మొక్క మోడ్‌లో మళ్లీ ప్రయత్నించండి',
      confirmCropTitle: 'ఈ పంట మీకు తెలుసా?',
      confirmCropWarning:
        'సహాయక పరీక్ష మాత్రమే: మీరు దిగువ పంటను ఎంచుకుంటే ఫలితం "రైతు నిర్ధారించిన పంట"గా చూపబడుతుంది (AI నిర్ధారణ కాదు). దయచేసి KVK అధికారిని సంప్రదించండి.',
      confirmCropBtn: 'ఎంచుకున్న పంటతో తెగులు పరీక్ష చేయండి',
      farmerConfirmedBadge: 'రైతు నిర్ధారించిన పంట (AI నిర్ధారణ కాదు)',
    },
    dashboard: {
      weatherTitle: 'ప్రత్యక్ష పొలం వాతావరణం & సూచన',
      forecastLabel: 'రాబోయే వాతావరణం',
      weatherUnavailable: 'ప్రస్తుతం ఈ పొలం ప్రాంతానికి వాతావరణ వివరాలు అందుబాటులో లేవు.',
      historyTitle: 'సేవ్ చేసిన పరీక్షల చరిత్ర',
      historySubtitle: 'మీ రైతు ఖాతాలో సురక్షితంగా భద్రపరచబడింది',
      emptyHistory: 'ఇంకా సేవ్ చేసిన పంట పరీక్షలు లేవు. ప్రారంభించడానికి ఫోటో అప్‌లోడ్ చేయండి.',
      openReport: 'పూర్తి 8-విభాగాల నివేదిక చూడండి',
      cropHealthOverview: 'పంట ఆరోగ్య సారాంశం',
    },
    errors: {
      network: 'కృషిమిత్ర AI సర్వర్‌కు కనెక్ట్ కాలేకపోయాము. దయచేసి నెట్‌వర్క్ తనిఖీ చేసి మళ్లీ ప్రయత్నించండి.',
      timeout: 'సర్వర్ స్పందనకు ఎక్కువ సమయం పట్టింది. కొద్దిసేపటి తర్వాత మళ్లీ ప్రయత్నించండి.',
      unauthorized: 'మీ సెషన్ గడువు ముగిసింది. కొనసాగడానికి దయచేసి మళ్లీ సైన్ ఇన్ చేయండి.',
      diagnosisUnavailable:
        'ఫోటో ఆధారిత పంట పరీక్ష ప్రస్తుతం తాత్కాలికంగా అందుబాటులో లేదు. మీరు మీ పాత పరీక్షల చరిత్రను చూడవచ్చు మరియు AI సహాయకుడిని వ్యవసాయ సలహాలు అడగవచ్చు.',
      generic: 'అభ్యర్థన పూర్తి చేయడంలో సమస్య ఎదురైంది. దయచేసి మళ్లీ ప్రయత్నించండి.',
    },
  },
}

export function getFriendlyErrorMessage(
  err: { errorCode?: string; status?: number; message?: string; isNetworkError?: boolean; isTimeout?: boolean } | null | undefined,
  language: SupportedLanguage = 'en',
): string {
  const t = UI_TEXT[language]?.errors ?? UI_TEXT.en.errors
  if (!err) return t.generic
  if (err.isNetworkError || err.errorCode === 'NETWORK_ERROR') return t.network
  if (err.isTimeout || err.errorCode === 'TIMEOUT') return t.timeout
  if (err.status === 401) return t.unauthorized
  if (
    err.status === 503 &&
    (err.errorCode === 'MODEL_NOT_READY' || err.errorCode === 'DISEASE_MODEL_NOT_READY')
  ) {
    return t.diagnosisUnavailable
  }
  const raw = (err.message || '').trim()
  if (!raw || /^(request failed with status|error code|internal_server_error|500|503)/i.test(raw)) {
    return t.generic
  }
  return raw
}
