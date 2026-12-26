import type { SupportedLanguage } from '../types/api'

export interface VoiceLanguageConfig {
  code: SupportedLanguage
  label: string
  nativeLabel: string
  speechLang: string
  voicePrefixes: string[]
  listeningLabel: string
  processingLabel: string
  speakingLabel: string
  pausedLabel: string
  readyLabel: string
  tapHint: string
  fallbackPlaceholder: string
  samplePrompts: string[]
  noVoiceWarning: string
}

export const VOICE_LANGUAGE_CONFIG: Record<SupportedLanguage, VoiceLanguageConfig> = {
  en: {
    code: 'en',
    label: 'English',
    nativeLabel: 'English',
    speechLang: 'en-IN',
    voicePrefixes: ['en-in', 'en-gb', 'en-us', 'en'],
    listeningLabel: 'Listening in English…',
    processingLabel: 'Thinking with KrishiMitra AI…',
    speakingLabel: 'Speaking response…',
    pausedLabel: 'Speech paused',
    readyLabel: 'Ready to listen',
    tapHint: 'Tap the microphone and speak your farming question clearly.',
    fallbackPlaceholder: 'Type your farming question here (fallback when mic is unavailable)…',
    samplePrompts: [
      'What disease is affecting my tomato plant?',
      'How can I protect rice from common pests naturally?',
      'How often should I irrigate cotton in black soil?',
    ],
    noVoiceWarning:
      'No English text-to-speech voice was found on this browser/device. Responses will still appear as text.',
  },
  hi: {
    code: 'hi',
    label: 'Hindi',
    nativeLabel: 'हिन्दी',
    speechLang: 'hi-IN',
    voicePrefixes: ['hi-in', 'hi'],
    listeningLabel: 'हिन्दी में सुन रहा हूँ…',
    processingLabel: 'कृषिमित्र AI उत्तर तैयार कर रहा है…',
    speakingLabel: 'उत्तर बोल रहा हूँ…',
    pausedLabel: 'आवाज़ रोकी गई है',
    readyLabel: 'सुनने के लिए तैयार',
    tapHint: 'माइक्रोफ़ोन दबाएं और अपना खेती से जुड़ा प्रश्न स्पष्ट बोलें।',
    fallbackPlaceholder: 'यहाँ अपना प्रश्न टाइप करें (माइक उपलब्ध न होने पर)…',
    samplePrompts: [
      'मेरे टमाटर के पौधे में कौन सा रोग लग सकता है?',
      'धान की फसल में कीटों की रोकथाम के प्राकृतिक उपाय क्या हैं?',
      'कपास में मिट्टी की नमी कैसे बनाए रखें?',
    ],
    noVoiceWarning:
      'इस ब्राउज़र/डिवाइस पर हिन्दी (hi-IN) वॉइस उपलब्ध नहीं है। उत्तर टेक्स्ट के रूप में दिखाया जाएगा — हम गलत भाषा की आवाज़ में नहीं पढ़ेंगे।',
  },
  te: {
    code: 'te',
    label: 'Telugu',
    nativeLabel: 'తెలుగు',
    speechLang: 'te-IN',
    voicePrefixes: ['te-in', 'te'],
    listeningLabel: 'తెలుగులో వింటున్నాను…',
    processingLabel: 'కృషిమిత్ర AI సమాధానం సిద్ధం చేస్తోంది…',
    speakingLabel: 'సమాధానం చదువుతున్నాను…',
    pausedLabel: 'మాట తాత్కాలికంగా ఆపబడింది',
    readyLabel: 'వినడానికి సిద్ధంగా ఉన్నాను',
    tapHint: 'మైక్రోఫోన్ నొక్కి మీ వ్యవసాయ ప్రశ్నను స్పష్టంగా మాట్లాడండి.',
    fallbackPlaceholder: 'మీ ప్రశ్నను ఇక్కడ టైప్ చేయండి (మైక్ అందుబాటులో లేకపోతే)…',
    samplePrompts: [
      'నా టమాటా మొక్కకు ఏ తెగులు వచ్చి ఉండవచ్చు?',
      'వరి పంటలో పురుగుల నియంత్రణకు సహజ పద్ధతులు ఏవి?',
      'మిరపలో ఆకు ముడుతను తగ్గించడానికి ఏ జాగ్రత్తలు తీసుకోవాలి?',
    ],
    noVoiceWarning:
      'ఈ బ్రౌజర్/పరికరంలో తెలుగు (te-IN) టెక్స్ట్-టు-స్పీచ్ వాయిస్ అందుబాటులో లేదు. సమాధానం టెక్స్ట్‌గా చూపబడుతుంది — వేరే భాష వాయిస్‌తో చదవదు.',
  },
}

/**
 * Strip markdown formatting and raw URLs before sending text to SpeechSynthesis
 * so spoken output sounds natural and farmer-friendly.
 */
export function sanitizeForSpeech(text: string): string {
  return text
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '$1')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/[*_`#>~]+/g, '')
    .replace(/\n{2,}/g, '. ')
    .replace(/\n/g, ', ')
    .replace(/\s{2,}/g, ' ')
    .trim()
}
