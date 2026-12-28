import type {
  DiseaseDetectionStatus,
  PlantIdentificationStatus,
  SupportedLanguage,
} from './api'

export interface FarmerUserProfile {
  id: string
  name: string
  full_name: string
  email: string
  phone: string
  preferredLanguage: SupportedLanguage
  farmLocation: string
  state: string
  district: string
}

export interface FarmProfile {
  id: string
  name: string
  location: string
  sizeAcres: number
  soilType: string
  irrigationType: string
  crops: string[]
  notes: string
  updatedAt: string
}

export interface DiagnosisHistoryItem {
  id: string
  timestamp: string
  filename: string
  hasImage?: boolean
  plantName: string | null
  cropIdentificationSource?: 'bioclip' | 'farmer_confirmed'
  bioclipVerified?: boolean
  plantStatus: PlantIdentificationStatus | string
  plantConfidence: number | null
  diseaseName: string | null
  diseaseStatus: DiseaseDetectionStatus | string | null
  diseaseConfidence: number | null
  isHealthy: boolean | null
  cropSupportTier?: string | null
  language?: SupportedLanguage
  summary: string
}

export interface ChatMessageItem {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: string
  language: SupportedLanguage
  model?: string
  error?: boolean
}

export type ThemeMode = 'light' | 'dark' | 'system'

export interface AppSettings {
  language: SupportedLanguage
  theme: ThemeMode
  notifications: {
    diagnosisAlerts: boolean
    weatherAdvisories: boolean
    soundEffects: boolean
  }
  defaultPlantPart: 'unknown' | 'whole_plant' | 'leaf' | 'flower' | 'fruit' | 'stem'
  voiceAutoSpeak: boolean
  voiceMuted: boolean
}
