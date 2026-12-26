import type { SupportedLanguage } from '../types/api'

export interface LanguageOption {
  code: SupportedLanguage
  label: string
  nativeLabel: string
  placeholder: string
  welcomeTitle: string
  welcomeSubtitle: string
  languageHint: string
  suggestions: string[]
}

export const LANGUAGE_OPTIONS: Record<SupportedLanguage, LanguageOption> = {
  en: {
    code: 'en',
    label: 'English',
    nativeLabel: 'English',
    placeholder: 'Ask about crop care, pests, irrigation, soil health, or disease prevention…',
    welcomeTitle: 'How can I help with your farm today?',
    welcomeSubtitle:
      'Ask in English, Hindi, or Telugu. Replies are grounded in your ingested agricultural knowledge base whenever relevant evidence is found.',
    languageHint: 'Type in English — the Groq backend responds in the language of your question.',
    suggestions: [
      'How can I manage early blight in tomato using preventive methods?',
      'What are integrated pest management practices for rice?',
      'How should I improve soil moisture retention in dryland cotton?',
      'What cultural practices help reduce chilli leaf curl virus?',
    ],
  },
  hi: {
    code: 'hi',
    label: 'Hindi',
    nativeLabel: 'हिन्दी',
    placeholder: 'फसल देखभाल, कीट प्रबंधन, सिंचाई या मिट्टी के स्वास्थ्य के बारे में पूछें…',
    welcomeTitle: 'आज मैं आपकी खेती में कैसे मदद कर सकता हूँ?',
    welcomeSubtitle:
      'हिन्दी, अंग्रेजी या तेलुगु में प्रश्न पूछें। जब संबंधित दस्तावेज़ उपलब्ध होते हैं, तो उत्तर कृषि ज्ञान भंडार के स्रोतों के साथ दिए जाते हैं।',
    languageHint: 'हिन्दी में प्रश्न लिखें — बैकएंड उसी भाषा में उत्तर देगा।',
    suggestions: [
      'टमाटर में अगेती झुलसा रोग की रोकथाम के जैविक और निवारक उपाय क्या हैं?',
      'धान की फसल में एकीकृत कीट प्रबंधन (IPM) कैसे करें?',
      'मिर्च में पत्ती मरोड़ रोग को कम करने के लिए क्या करें?',
      'कपास की फसल में मिट्टी की नमी कैसे बनाए रखें?',
    ],
  },
  te: {
    code: 'te',
    label: 'Telugu',
    nativeLabel: 'తెలుగు',
    placeholder: 'పంట సంరక్షణ, పురుగుల నియంత్రణ, నీటిపారుదల లేదా నేల ఆరోగ్యం గురించి అడగండి…',
    welcomeTitle: 'ఈరోజు మీ వ్యవసాయంలో నేను ఎలా సహాయం చేయగలను?',
    welcomeSubtitle:
      'తెలుగు, హిందీ లేదా ఆంగ్లంలో అడగండి. సంబంధిత ఆధారాలు అందుబాటులో ఉన్నప్పుడు సమాధానాలు వ్యవసాయ జ్ఞాన భాండాగారం ఆధారంగా ఇవ్వబడతాయి.',
    languageHint: 'తెలుగులో ప్రశ్న టైప్ చేయండి — బ్యాకెండ్ అదే భాషలో సమాధానం ఇస్తుంది.',
    suggestions: [
      'టమాటా పంటలో ఆకు మచ్చ తెగులును నివారించే సహజ పద్ధతులు ఏమిటి?',
      'వరి పంటలో సమగ్ర సస్యరక్షణ (IPM) పద్ధతులు ఏవి?',
      'మిరపలో ఆకు ముడుత తెగులును తగ్గించడానికి ఎలాంటి జాగ్రత్తలు తీసుకోవాలి?',
      'పత్తి పంటలో నేల తేమను కాపాడుకోవడానికి ఏ పద్ధతులు ఉపయోగపడతాయి?',
    ],
  },
}

export const PLANT_PART_OPTIONS = [
  { value: 'unknown', label: 'Auto / Unknown' },
  { value: 'leaf', label: 'Leaf' },
  { value: 'whole_plant', label: 'Whole Plant' },
  { value: 'fruit', label: 'Fruit / Grain' },
  { value: 'flower', label: 'Flower / Panicle' },
  { value: 'stem', label: 'Stem / Stalk' },
] as const
