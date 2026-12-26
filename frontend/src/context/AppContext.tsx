import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react'
import {
  clearStoredToken,
  createFarmRecord,
  deleteDiagnosisHistoryItem,
  deleteFarmRecord,
  fetchCurrentUser,
  fileToCompressedBase64,
  getStoredToken,
  listDiagnosisHistory,
  listFarms,
  loginAccount,
  logoutAccount,
  registerAuthInterceptors,
  saveDiagnosisHistory,
  signUpAccount,
  updateCurrentUser,
  updateFarmRecord,
  type BackendFarmRecord,
  type HistorySummaryRecord,
  type LoginPayload,
  type SignUpPayload,
  type UpdateProfilePayload,
  type UserProfile,
} from '../services'
import type { DiseaseDetectResponse } from '../types/api'
import type {
  AppSettings,
  ChatMessageItem,
  DiagnosisHistoryItem,
  FarmerUserProfile,
  FarmProfile,
} from '../types/app'
import { createId, readStorage, writeStorage } from '../utils/formatters'

const STORAGE_KEYS = {
  activeFarmId: 'krishimitra_active_farm_id_v2',
  chat: 'krishimitra_chat_v2',
  voice: 'krishimitra_voice_v2',
  settings: 'krishimitra_settings_v2',
}

const DEFAULT_SETTINGS: AppSettings = {
  language: 'en',
  theme: 'light',
  notifications: {
    diagnosisAlerts: true,
    weatherAdvisories: true,
    knowledgeUpdates: true,
    soundEffects: false,
  },
  defaultPlantPart: 'unknown',
  defaultTopK: 4,
  useRagByDefault: true,
  voiceAutoSpeak: true,
  voiceMuted: false,
}

function mapUser(u: UserProfile): FarmerUserProfile {
  return {
    id: u.id,
    name: u.full_name,
    full_name: u.full_name,
    email: u.email,
    phone: u.phone_number || '',
    preferredLanguage: u.preferred_language || 'en',
    farmLocation: u.farm_location || [u.district, u.state].filter(Boolean).join(', '),
    district: u.district || '',
    state: u.state || '',
  }
}

function mapFarm(f: BackendFarmRecord): FarmProfile {
  return {
    id: f.id,
    name: f.name,
    location: f.location,
    sizeAcres: f.size_acres,
    soilType: f.soil_type,
    irrigationType: f.irrigation_type,
    crops: f.crops ?? [],
    notes: f.notes ?? '',
    updatedAt: f.updated_at,
  }
}

function mapHistoryItem(h: HistorySummaryRecord): DiagnosisHistoryItem {
  return {
    id: h.id,
    timestamp: h.created_at,
    filename: h.filename,
    hasImage: h.has_image,
    plantName: h.plant_name,
    cropIdentificationSource:
      h.crop_identification_source === 'farmer_confirmed' ? 'farmer_confirmed' : 'bioclip',
    bioclipVerified: h.bioclip_verified,
    plantStatus: h.plant_status,
    plantConfidence: h.plant_confidence,
    diseaseName: h.disease_name,
    diseaseStatus: h.disease_status,
    diseaseConfidence: h.disease_confidence,
    isHealthy: h.is_healthy,
    cropSupportTier: h.crop_support_tier,
    language: h.language,
    summary: h.summary,
  }
}

interface AppContextValue {
  user: FarmerUserProfile | null
  isAuthenticated: boolean
  authLoading: boolean
  signUp: (payload: SignUpPayload) => Promise<void>
  signIn: (payload: LoginPayload) => Promise<void>
  signOut: () => Promise<void>
  updateUserProfile: (patch: UpdateProfilePayload) => Promise<void>
  farms: FarmProfile[]
  activeFarmId: string | null
  activeFarm: FarmProfile | null
  setActiveFarmId: (id: string) => void
  addFarm: (farm: Omit<FarmProfile, 'id' | 'updatedAt'>) => Promise<FarmProfile>
  updateFarm: (id: string, patch: Partial<Omit<FarmProfile, 'id' | 'updatedAt'>>) => Promise<void>
  deleteFarm: (id: string) => Promise<void>
  diagnosisHistory: DiagnosisHistoryItem[]
  saveServerDiagnosis: (params: {
    file: File | null
    filename: string
    farmId?: string | null
    report: DiseaseDetectResponse
  }) => Promise<void>
  deleteDiagnosisRecord: (recordId: string) => Promise<void>
  refreshWorkspaceData: () => Promise<void>
  chatMessages: ChatMessageItem[]
  addChatMessage: (message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => ChatMessageItem
  clearChatMessages: () => void
  voiceMessages: ChatMessageItem[]
  addVoiceMessage: (message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => ChatMessageItem
  clearVoiceMessages: () => void
  settings: AppSettings
  updateSettings: (patch: Partial<AppSettings>) => void
  updateNotificationPrefs: (patch: Partial<AppSettings['notifications']>) => void
}

const AppContext = createContext<AppContextValue | undefined>(undefined)

export function AppProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<FarmerUserProfile | null>(null)
  const [authLoading, setAuthLoading] = useState<boolean>(true)
  const [farms, setFarms] = useState<FarmProfile[]>([])
  const [activeFarmId, setActiveFarmIdState] = useState<string | null>(() =>
    readStorage<string | null>(STORAGE_KEYS.activeFarmId, null),
  )
  const [diagnosisHistory, setDiagnosisHistory] = useState<DiagnosisHistoryItem[]>([])
  const [chatMessages, setChatMessages] = useState<ChatMessageItem[]>(() =>
    readStorage<ChatMessageItem[]>(STORAGE_KEYS.chat, []),
  )
  const [voiceMessages, setVoiceMessages] = useState<ChatMessageItem[]>(() =>
    readStorage<ChatMessageItem[]>(STORAGE_KEYS.voice, []),
  )
  const [settings, setSettings] = useState<AppSettings>(() => {
    const stored = readStorage<Partial<AppSettings>>(STORAGE_KEYS.settings, {})
    return {
      ...DEFAULT_SETTINGS,
      ...stored,
      notifications: {
        ...DEFAULT_SETTINGS.notifications,
        ...(stored.notifications ?? {}),
      },
    }
  })

  useEffect(() => writeStorage(STORAGE_KEYS.activeFarmId, activeFarmId), [activeFarmId])
  useEffect(() => writeStorage(STORAGE_KEYS.chat, chatMessages), [chatMessages])
  useEffect(() => writeStorage(STORAGE_KEYS.voice, voiceMessages), [voiceMessages])
  useEffect(() => writeStorage(STORAGE_KEYS.settings, settings), [settings])

  // Apply light/dark/system theme class
  useEffect(() => {
    const root = document.documentElement
    const media = window.matchMedia('(prefers-color-scheme: dark)')

    const applyTheme = () => {
      const shouldBeDark =
        settings.theme === 'dark' || (settings.theme === 'system' && media.matches)
      root.classList.toggle('dark', shouldBeDark)
    }

    applyTheme()
    media.addEventListener('change', applyTheme)
    return () => media.removeEventListener('change', applyTheme)
  }, [settings.theme])

  const loadAccountWorkspace = useCallback(async () => {
    const [farmRows, historyRows] = await Promise.all([
      listFarms().catch(() => [] as BackendFarmRecord[]),
      listDiagnosisHistory(40).catch(() => [] as HistorySummaryRecord[]),
    ])
    const mappedFarms = farmRows.map(mapFarm)
    setFarms(mappedFarms)
    setActiveFarmIdState((curr) =>
      curr && mappedFarms.some((f) => f.id === curr) ? curr : mappedFarms[0]?.id ?? null,
    )
    setDiagnosisHistory(historyRows.map(mapHistoryItem))
  }, [])

  const clearSessionState = useCallback(() => {
    clearStoredToken()
    setUser(null)
    setFarms([])
    setActiveFarmIdState(null)
    setDiagnosisHistory([])
  }, [])

  // Initialize auth interceptor & restore existing valid session on mount
  useEffect(() => {
    registerAuthInterceptors(() => {
      clearSessionState()
    })

    const restoreSession = async () => {
      const token = getStoredToken()
      if (!token) {
        setAuthLoading(false)
        return
      }
      try {
        const profile = await fetchCurrentUser()
        const mapped = mapUser(profile)
        setUser(mapped)
        setSettings((prev) => ({
          ...prev,
          language: mapped.preferredLanguage || prev.language,
        }))
        await loadAccountWorkspace()
      } catch {
        clearSessionState()
      } finally {
        setAuthLoading(false)
      }
    }

    void restoreSession()
  }, [clearSessionState, loadAccountWorkspace])

  const signUp = useCallback(
    async (payload: SignUpPayload) => {
      const auth = await signUpAccount(payload)
      const mapped = mapUser(auth.user)
      setUser(mapped)
      setSettings((prev) => ({ ...prev, language: mapped.preferredLanguage }))
      await loadAccountWorkspace()
    },
    [loadAccountWorkspace],
  )

  const signIn = useCallback(
    async (payload: LoginPayload) => {
      const auth = await loginAccount(payload)
      const mapped = mapUser(auth.user)
      setUser(mapped)
      setSettings((prev) => ({ ...prev, language: mapped.preferredLanguage }))
      await loadAccountWorkspace()
    },
    [loadAccountWorkspace],
  )

  const signOut = useCallback(async () => {
    await logoutAccount()
    clearSessionState()
  }, [clearSessionState])

  const updateUserProfile = useCallback(async (patch: UpdateProfilePayload) => {
    const updated = await updateCurrentUser(patch)
    const mapped = mapUser(updated)
    setUser(mapped)
    if (patch.preferred_language) {
      setSettings((prev) => ({ ...prev, language: patch.preferred_language! }))
    }
  }, [])

  const setActiveFarmId = useCallback((id: string) => {
    setActiveFarmIdState(id)
  }, [])

  const addFarm = useCallback(async (farm: Omit<FarmProfile, 'id' | 'updatedAt'>) => {
    const created = await createFarmRecord({
      name: farm.name,
      location: farm.location,
      size_acres: farm.sizeAcres,
      soil_type: farm.soilType,
      irrigation_type: farm.irrigationType,
      crops: farm.crops,
      notes: farm.notes,
    })
    const mapped = mapFarm(created)
    setFarms((prev) => [mapped, ...prev])
    setActiveFarmIdState(mapped.id)
    return mapped
  }, [])

  const updateFarm = useCallback(
    async (id: string, patch: Partial<Omit<FarmProfile, 'id' | 'updatedAt'>>) => {
      const updated = await updateFarmRecord(id, {
        name: patch.name,
        location: patch.location,
        size_acres: patch.sizeAcres,
        soil_type: patch.soilType,
        irrigation_type: patch.irrigationType,
        crops: patch.crops,
        notes: patch.notes,
      })
      const mapped = mapFarm(updated)
      setFarms((prev) => prev.map((f) => (f.id === id ? mapped : f)))
    },
    [],
  )

  const deleteFarm = useCallback(async (id: string) => {
    await deleteFarmRecord(id)
    setFarms((prev) => {
      const next = prev.filter((farm) => farm.id !== id)
      setActiveFarmIdState((current) => (current === id ? next[0]?.id ?? null : current))
      return next
    })
  }, [])

  const saveServerDiagnosis = useCallback(
    async ({
      file,
      filename,
      farmId,
      report,
    }: {
      file: File | null
      filename: string
      farmId?: string | null
      report: DiseaseDetectResponse
    }) => {
      if (!getStoredToken()) return
      const imageBase64 = file ? await fileToCompressedBase64(file) : null
      const saved = await saveDiagnosisHistory({
        farm_id: farmId ?? null,
        filename,
        image_data_base64: imageBase64,
        report,
      })
      setDiagnosisHistory((prev) => [mapHistoryItem(saved), ...prev])
    },
    [],
  )

  const deleteDiagnosisRecord = useCallback(async (recordId: string) => {
    await deleteDiagnosisHistoryItem(recordId)
    setDiagnosisHistory((prev) => prev.filter((item) => item.id !== recordId))
  }, [])

  const refreshWorkspaceData = useCallback(async () => {
    if (!getStoredToken()) return
    await loadAccountWorkspace()
  }, [loadAccountWorkspace])

  const addChatMessage = useCallback((message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => {
    const entry: ChatMessageItem = {
      ...message,
      id: createId('msg'),
      timestamp: new Date().toISOString(),
    }
    setChatMessages((prev) => [...prev, entry])
    return entry
  }, [])

  const clearChatMessages = useCallback(() => {
    setChatMessages([])
  }, [])

  const addVoiceMessage = useCallback((message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => {
    const entry: ChatMessageItem = {
      ...message,
      id: createId('vmsg'),
      timestamp: new Date().toISOString(),
    }
    setVoiceMessages((prev) => [...prev, entry])
    return entry
  }, [])

  const clearVoiceMessages = useCallback(() => {
    setVoiceMessages([])
  }, [])

  const updateSettings = useCallback(
    (patch: Partial<AppSettings>) => {
      setSettings((prev) => ({ ...prev, ...patch }))
      if (patch.language && getStoredToken()) {
        void updateCurrentUser({ preferred_language: patch.language })
          .then((updated) => setUser(mapUser(updated)))
          .catch(() => {
            // keep local preference even if offline
          })
      }
    },
    [],
  )

  const updateNotificationPrefs = useCallback((patch: Partial<AppSettings['notifications']>) => {
    setSettings((prev) => ({
      ...prev,
      notifications: {
        ...prev.notifications,
        ...patch,
      },
    }))
  }, [])

  const activeFarm = farms.find((f) => f.id === activeFarmId) ?? farms[0] ?? null

  return (
    <AppContext.Provider
      value={{
        user,
        isAuthenticated: Boolean(user),
        authLoading,
        signUp,
        signIn,
        signOut,
        updateUserProfile,
        farms,
        activeFarmId,
        activeFarm,
        setActiveFarmId,
        addFarm,
        updateFarm,
        deleteFarm,
        diagnosisHistory,
        saveServerDiagnosis,
        deleteDiagnosisRecord,
        refreshWorkspaceData,
        chatMessages,
        addChatMessage,
        clearChatMessages,
        voiceMessages,
        addVoiceMessage,
        clearVoiceMessages,
        settings,
        updateSettings,
        updateNotificationPrefs,
      }}
    >
      {children}
    </AppContext.Provider>
  )
}

export function useApp() {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp must be used inside AppProvider')
  return ctx
}
