import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import {
  addChatConversationMessage,
  clearStoredToken,
  createChatConversation,
  createFarmRecord,
  deleteChatConversation,
  deleteDiagnosisHistoryItem,
  deleteFarmRecord,
  fetchCurrentUser,
  fileToCompressedBase64,
  getChatConversation,
  getStoredToken,
  listChatConversations,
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
  type ChatConversationSummaryRecord,
  type HistorySummaryRecord,
  type LoginPayload,
  type SignUpPayload,
  type UpdateProfilePayload,
  type UserProfile,
} from '../services'
import type {
  ChatSourceCitation,
  DiseaseDetectResponse,
  KnowledgeBaseStatus,
  SupportedLanguage,
} from '../types/api'
import type {
  AppSettings,
  ChatMessageItem,
  DiagnosisHistoryItem,
  FarmerUserProfile,
  FarmProfile,
} from '../types/app'
import {
  buildConversationTitle,
  mapConversationMessageToItem,
  mergeChatMessageWithoutDuplicate,
  partitionConversationsByChannel,
  type ChatChannel,
} from '../utils/chatHistory'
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

interface PersistMessageParams {
  conversationId?: string | null
  firstMessageTitle?: string
  tempId?: string
  role: 'user' | 'assistant'
  content: string
  language: SupportedLanguage
  model?: string
  ragGrounded?: boolean
  knowledgeBaseStatus?: KnowledgeBaseStatus
  sources?: ChatSourceCitation[]
  evidenceNotice?: string | null
}

interface PersistMessageResult {
  conversationId: string | null
  messageId: string | null
  saved: boolean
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
  chatConversations: ChatConversationSummaryRecord[]
  activeChatConversationId: string | null
  chatHistoryLoading: boolean
  addChatMessage: (message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => ChatMessageItem
  clearChatMessages: () => void
  selectChatConversation: (conversationId: string) => Promise<void>
  startNewChatConversation: () => void
  deleteChatConversationById: (conversationId: string) => Promise<void>
  voiceMessages: ChatMessageItem[]
  voiceConversations: ChatConversationSummaryRecord[]
  activeVoiceConversationId: string | null
  voiceHistoryLoading: boolean
  addVoiceMessage: (message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => ChatMessageItem
  clearVoiceMessages: () => void
  selectVoiceConversation: (conversationId: string) => Promise<void>
  startNewVoiceConversation: () => void
  deleteVoiceConversationById: (conversationId: string) => Promise<void>
  persistConversationMessage: (
    channel: ChatChannel,
    params: PersistMessageParams,
  ) => Promise<PersistMessageResult>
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
    getStoredToken() ? [] : readStorage<ChatMessageItem[]>(STORAGE_KEYS.chat, []),
  )
  const [voiceMessages, setVoiceMessages] = useState<ChatMessageItem[]>(() =>
    getStoredToken() ? [] : readStorage<ChatMessageItem[]>(STORAGE_KEYS.voice, []),
  )
  const [chatConversations, setChatConversations] = useState<ChatConversationSummaryRecord[]>([])
  const [voiceConversations, setVoiceConversations] = useState<ChatConversationSummaryRecord[]>([])
  const [activeChatConversationId, setActiveChatConversationId] = useState<string | null>(null)
  const [activeVoiceConversationId, setActiveVoiceConversationId] = useState<string | null>(null)
  const [chatHistoryLoading, setChatHistoryLoading] = useState<boolean>(false)
  const [voiceHistoryLoading, setVoiceHistoryLoading] = useState<boolean>(false)

  const activeChatConvIdRef = useRef<string | null>(null)
  const activeVoiceConvIdRef = useRef<string | null>(null)
  const settingsLanguageRef = useRef<SupportedLanguage>('en')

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

  useEffect(() => {
    settingsLanguageRef.current = settings.language
  }, [settings.language])

  useEffect(() => {
    activeChatConvIdRef.current = activeChatConversationId
  }, [activeChatConversationId])

  useEffect(() => {
    activeVoiceConvIdRef.current = activeVoiceConversationId
  }, [activeVoiceConversationId])

  useEffect(() => writeStorage(STORAGE_KEYS.activeFarmId, activeFarmId), [activeFarmId])
  // Preserve legacy localStorage chat/voice data untouched when authenticated with MySQL.
  useEffect(() => {
    if (!user && !authLoading && !getStoredToken()) {
      writeStorage(STORAGE_KEYS.chat, chatMessages)
    }
  }, [authLoading, chatMessages, user])
  useEffect(() => {
    if (!user && !authLoading && !getStoredToken()) {
      writeStorage(STORAGE_KEYS.voice, voiceMessages)
    }
  }, [authLoading, user, voiceMessages])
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
    setChatHistoryLoading(true)
    setVoiceHistoryLoading(true)
    const [farmRows, historyRows, convRows] = await Promise.all([
      listFarms().catch(() => [] as BackendFarmRecord[]),
      listDiagnosisHistory(40).catch(() => [] as HistorySummaryRecord[]),
      listChatConversations(100).catch(() => [] as ChatConversationSummaryRecord[]),
    ])
    const mappedFarms = farmRows.map(mapFarm)
    setFarms(mappedFarms)
    setActiveFarmIdState((curr) =>
      curr && mappedFarms.some((f) => f.id === curr) ? curr : mappedFarms[0]?.id ?? null,
    )
    setDiagnosisHistory(historyRows.map(mapHistoryItem))

    const { chat, voice } = partitionConversationsByChannel(convRows)
    setChatConversations(chat)
    setVoiceConversations(voice)

    const fallbackLang = settingsLanguageRef.current
    const loadLatestMessages = async (
      list: ChatConversationSummaryRecord[],
      setConvId: (id: string | null) => void,
      idRef: { current: string | null },
      setMessages: (items: ChatMessageItem[]) => void,
      setLoading: (flag: boolean) => void,
    ) => {
      try {
        const latest = list[0]
        if (!latest) {
          idRef.current = null
          setConvId(null)
          setMessages([])
          return
        }
        idRef.current = latest.id
        setConvId(latest.id)
        const detail = await getChatConversation(latest.id)
        setMessages(
          detail.messages.map((m) => mapConversationMessageToItem(m, detail.language ?? fallbackLang)),
        )
      } catch {
        setMessages([])
      } finally {
        setLoading(false)
      }
    }

    await Promise.all([
      loadLatestMessages(
        chat,
        setActiveChatConversationId,
        activeChatConvIdRef,
        setChatMessages,
        setChatHistoryLoading,
      ),
      loadLatestMessages(
        voice,
        setActiveVoiceConversationId,
        activeVoiceConvIdRef,
        setVoiceMessages,
        setVoiceHistoryLoading,
      ),
    ])
  }, [])

  const clearSessionState = useCallback(() => {
    clearStoredToken()
    setUser(null)
    setFarms([])
    setActiveFarmIdState(null)
    setDiagnosisHistory([])
    setChatConversations([])
    setVoiceConversations([])
    activeChatConvIdRef.current = null
    activeVoiceConvIdRef.current = null
    setActiveChatConversationId(null)
    setActiveVoiceConversationId(null)
    setChatMessages([])
    setVoiceMessages([])
    setChatHistoryLoading(false)
    setVoiceHistoryLoading(false)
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
    setChatMessages((prev) => mergeChatMessageWithoutDuplicate(prev, entry))
    return entry
  }, [])

  const addVoiceMessage = useCallback((message: Omit<ChatMessageItem, 'id' | 'timestamp'>) => {
    const entry: ChatMessageItem = {
      ...message,
      id: createId('vmsg'),
      timestamp: new Date().toISOString(),
    }
    setVoiceMessages((prev) => mergeChatMessageWithoutDuplicate(prev, entry))
    return entry
  }, [])

  const selectConversationForChannel = useCallback(
    async (channel: ChatChannel, conversationId: string) => {
      if (!getStoredToken()) return
      const setLoading = channel === 'voice' ? setVoiceHistoryLoading : setChatHistoryLoading
      const setMessages = channel === 'voice' ? setVoiceMessages : setChatMessages
      const setConvId =
        channel === 'voice' ? setActiveVoiceConversationId : setActiveChatConversationId
      const idRef = channel === 'voice' ? activeVoiceConvIdRef : activeChatConvIdRef

      setLoading(true)
      try {
        const detail = await getChatConversation(conversationId)
        idRef.current = detail.id
        setConvId(detail.id)
        setMessages(
          detail.messages.map((m) =>
            mapConversationMessageToItem(m, detail.language ?? settingsLanguageRef.current),
          ),
        )
      } finally {
        setLoading(false)
      }
    },
    [],
  )

  const selectChatConversation = useCallback(
    (conversationId: string) => selectConversationForChannel('chat', conversationId),
    [selectConversationForChannel],
  )

  const selectVoiceConversation = useCallback(
    (conversationId: string) => selectConversationForChannel('voice', conversationId),
    [selectConversationForChannel],
  )

  const startNewChatConversation = useCallback(() => {
    activeChatConvIdRef.current = null
    setActiveChatConversationId(null)
    setChatMessages([])
  }, [])

  const startNewVoiceConversation = useCallback(() => {
    activeVoiceConvIdRef.current = null
    setActiveVoiceConversationId(null)
    setVoiceMessages([])
  }, [])

  const deleteConversationForChannel = useCallback(
    async (channel: ChatChannel, conversationId: string) => {
      if (!getStoredToken()) return
      await deleteChatConversation(conversationId)

      const setList = channel === 'voice' ? setVoiceConversations : setChatConversations
      const setConvId =
        channel === 'voice' ? setActiveVoiceConversationId : setActiveChatConversationId
      const idRef = channel === 'voice' ? activeVoiceConvIdRef : activeChatConvIdRef
      const setMessages = channel === 'voice' ? setVoiceMessages : setChatMessages
      const setLoading = channel === 'voice' ? setVoiceHistoryLoading : setChatHistoryLoading

      let nextIdToLoad: string | null = null
      const wasActive = idRef.current === conversationId
      setList((prev) => {
        const remaining = prev.filter((c) => c.id !== conversationId)
        if (wasActive) {
          nextIdToLoad = remaining[0]?.id ?? null
        }
        return remaining
      })

      if (wasActive) {
        if (nextIdToLoad) {
          setLoading(true)
          try {
            const detail = await getChatConversation(nextIdToLoad)
            idRef.current = detail.id
            setConvId(detail.id)
            setMessages(
              detail.messages.map((m) =>
                mapConversationMessageToItem(m, detail.language ?? settingsLanguageRef.current),
              ),
            )
          } catch {
            idRef.current = null
            setConvId(null)
            setMessages([])
          } finally {
            setLoading(false)
          }
        } else {
          idRef.current = null
          setConvId(null)
          setMessages([])
        }
      }
    },
    [],
  )

  const deleteChatConversationById = useCallback(
    (conversationId: string) => deleteConversationForChannel('chat', conversationId),
    [deleteConversationForChannel],
  )

  const deleteVoiceConversationById = useCallback(
    (conversationId: string) => deleteConversationForChannel('voice', conversationId),
    [deleteConversationForChannel],
  )

  const clearChatMessages = useCallback(() => {
    const activeId = activeChatConvIdRef.current
    if (getStoredToken() && activeId) {
      void deleteChatConversationById(activeId).catch(() => {
        activeChatConvIdRef.current = null
        setActiveChatConversationId(null)
        setChatMessages([])
      })
      return
    }
    setChatMessages([])
  }, [deleteChatConversationById])

  const clearVoiceMessages = useCallback(() => {
    const activeId = activeVoiceConvIdRef.current
    if (getStoredToken() && activeId) {
      void deleteVoiceConversationById(activeId).catch(() => {
        activeVoiceConvIdRef.current = null
        setActiveVoiceConversationId(null)
        setVoiceMessages([])
      })
      return
    }
    setVoiceMessages([])
  }, [deleteVoiceConversationById])

  const persistConversationMessage = useCallback(
    async (channel: ChatChannel, params: PersistMessageParams): Promise<PersistMessageResult> => {
      if (!getStoredToken()) {
        return { conversationId: null, messageId: null, saved: false }
      }

      const idRef = channel === 'voice' ? activeVoiceConvIdRef : activeChatConvIdRef
      const setConvId =
        channel === 'voice' ? setActiveVoiceConversationId : setActiveChatConversationId
      const setList = channel === 'voice' ? setVoiceConversations : setChatConversations
      const setMessages = channel === 'voice' ? setVoiceMessages : setChatMessages

      let targetConversationId = params.conversationId ?? idRef.current
      if (!targetConversationId) {
        const created = await createChatConversation({
          title: buildConversationTitle(params.firstMessageTitle || params.content, channel),
          language: params.language,
        })
        targetConversationId = created.id
        idRef.current = created.id
        setConvId(created.id)
        const summary: ChatConversationSummaryRecord = {
          id: created.id,
          user_id: created.user_id,
          title: created.title,
          language: created.language,
          message_count: 0,
          created_at: created.created_at,
          updated_at: created.updated_at,
        }
        setList((prev) => [summary, ...prev.filter((c) => c.id !== summary.id)])
      }

      const savedMsg = await addChatConversationMessage(targetConversationId, {
        sender: params.role,
        message_text: params.content,
        language: params.language,
        model_name: params.model ?? null,
        rag_grounded: params.ragGrounded ?? false,
        knowledge_base_status: params.knowledgeBaseStatus ?? null,
        sources: params.sources ?? null,
        evidence_notice: params.evidenceNotice ?? null,
      })

      const mappedItem: ChatMessageItem = {
        ...mapConversationMessageToItem(savedMsg, params.language),
        ragGrounded: savedMsg.rag_grounded ?? params.ragGrounded,
        knowledgeBaseStatus: savedMsg.knowledge_base_status ?? params.knowledgeBaseStatus,
        sources:
          savedMsg.sources && savedMsg.sources.length > 0 ? savedMsg.sources : params.sources,
        evidenceNotice: savedMsg.evidence_notice ?? params.evidenceNotice,
      }

      setMessages((prev) => {
        if (params.tempId) {
          const idx = prev.findIndex((item) => item.id === params.tempId)
          if (idx >= 0) {
            const next = [...prev]
            next[idx] = { ...next[idx], ...mappedItem }
            return next
          }
        }
        return mergeChatMessageWithoutDuplicate(prev, mappedItem)
      })

      setList((prev) => {
        const match = prev.find((c) => c.id === targetConversationId)
        if (!match) return prev
        const updatedSummary: ChatConversationSummaryRecord = {
          ...match,
          message_count: match.message_count + 1,
          updated_at: savedMsg.created_at,
        }
        return [updatedSummary, ...prev.filter((c) => c.id !== targetConversationId)]
      })

      return {
        conversationId: targetConversationId,
        messageId: savedMsg.id,
        saved: true,
      }
    },
    [],
  )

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
        chatConversations,
        activeChatConversationId,
        chatHistoryLoading,
        addChatMessage,
        clearChatMessages,
        selectChatConversation,
        startNewChatConversation,
        deleteChatConversationById,
        voiceMessages,
        voiceConversations,
        activeVoiceConversationId,
        voiceHistoryLoading,
        addVoiceMessage,
        clearVoiceMessages,
        selectVoiceConversation,
        startNewVoiceConversation,
        deleteVoiceConversationById,
        persistConversationMessage,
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
