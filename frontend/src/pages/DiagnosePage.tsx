import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Leaf,
  Loader2,
  Lock,
  MapPin,
  Microscope,
  Navigation,
  Plus,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'
import { DiseaseResultPanel, PlantResultPanel } from '../components/DiagnosisResultPanel'
import { ImageDropzone } from '../components/ImageDropzone'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Select } from '../components/ui/Input'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import {
  ApiClientError,
  detectDisease,
  getSupportedCrops,
  identifyPlant,
} from '../services'
import type {
  DiseaseDetectResponse,
  PlantIdentificationResponse,
  PlantPartHint,
  SupportedCropsResponse,
  SupportedLanguage,
} from '../types/api'
import { PLANT_PART_OPTIONS } from '../utils/chatI18n'
import { BIOCLIP_CROP_CATALOG } from '../utils/cropCatalog'
import { getFriendlyErrorMessage, UI_TEXT } from '../utils/uiI18n'

const QUICK_SYMPTOM_CHIPS = [
  'White powdery spots',
  'Yellowing',
  'Brown/black spots',
  'Wilting',
  'Leaf holes',
  'Curling',
]

export function DiagnosePage() {
  const { user, settings, activeFarm, updateSettings, saveServerDiagnosis } = useApp()
  const { showToast } = useToast()

  const extraInputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [additionalFiles, setAdditionalFiles] = useState<File[]>([])
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [plantPart, setPlantPart] = useState<PlantPartHint>(settings.defaultPlantPart)
  const [language, setLanguage] = useState<SupportedLanguage>(settings.language)
  const [includeGuidance, setIncludeGuidance] = useState(true)
  const [explainWithAi, setExplainWithAi] = useState(true)
  const [observedSymptoms, setObservedSymptoms] = useState('')
  const [locationName, setLocationName] = useState<string>(
    activeFarm?.location ?? user?.farmLocation ?? '',
  )
  const [gpsCoords, setGpsCoords] = useState<{ lat: number; lon: number } | null>(null)
  const [gpsLoading, setGpsLoading] = useState(false)
  const [confirmedCropSelection, setConfirmedCropSelection] = useState<string>('')

  const [isIdentifying, setIsIdentifying] = useState(false)
  const [isDetecting, setIsDetecting] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [lastFailedAction, setLastFailedAction] = useState<'identify' | 'detect' | null>(null)

  const [plantResult, setPlantResult] = useState<PlantIdentificationResponse | null>(null)
  const [diseaseResult, setDiseaseResult] = useState<DiseaseDetectResponse | null>(null)

  const t = UI_TEXT[language] ?? UI_TEXT.en

  // Keep default location & language synced with active farm/profile
  useEffect(() => {
    setLanguage(settings.language)
  }, [settings.language])

  useEffect(() => {
    if (!locationName && !gpsCoords) {
      const fallbackLoc = activeFarm?.location || user?.farmLocation || ''
      if (fallbackLoc) setLocationName(fallbackLoc)
    }
  }, [activeFarm?.location, user?.farmLocation, locationName, gpsCoords])

  // Live supported crops from GET /api/disease/supported-crops
  const [supportedInfo, setSupportedInfo] = useState<SupportedCropsResponse | null>(null)
  const [supportedLoading, setSupportedLoading] = useState(true)
  const [supportedError, setSupportedError] = useState<string | null>(null)

  const loadSupportedCrops = useCallback(async () => {
    setSupportedLoading(true)
    setSupportedError(null)
    try {
      const data = await getSupportedCrops()
      setSupportedInfo(data)
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setSupportedError(getFriendlyErrorMessage(apiErr, language))
    } finally {
      setSupportedLoading(false)
    }
  }, [language])

  useEffect(() => {
    void loadSupportedCrops()
  }, [loadSupportedCrops])

  // Clean up object URL on change/unmount
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const resetResults = () => {
    setPlantResult(null)
    setDiseaseResult(null)
    setErrorMessage(null)
    setLastFailedAction(null)
    setConfirmedCropSelection('')
  }

  const handleFileSelect = (nextFile: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(nextFile)
    setAdditionalFiles([])
    setPreviewUrl(URL.createObjectURL(nextFile))
    resetResults()
  }

  const handleFileClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(null)
    setAdditionalFiles([])
    setPreviewUrl(null)
    resetResults()
  }

  const handleAddExtraFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return
    const valid = Array.from(files).filter((f) =>
      ['image/jpeg', 'image/png', 'image/webp'].includes(f.type),
    )
    if (valid.length === 0) {
      showToast('Please select JPEG, PNG, or WEBP photos.', 'error')
      return
    }
    setAdditionalFiles((prev) => [...prev, ...valid].slice(0, 3))
    resetResults()
  }

  const handleIdentify = async (overridePart?: PlantPartHint) => {
    if (!file) return
    const activePart = overridePart ?? plantPart
    if (overridePart) {
      setPlantPart(overridePart)
    }
    setIsIdentifying(true)
    setErrorMessage(null)
    setLastFailedAction(null)
    setDiseaseResult(null)

    try {
      // If user already chose a fallback crop upfront, run unified two-stage pipeline directly:
      // backend still runs BioCLIP first and only uses farmer_confirmed_crop if BioCLIP is uncertain.
      if (confirmedCropSelection) {
        await runDiseasePipeline(confirmedCropSelection, activePart, true)
        return
      }

      const result = await identifyPlant(file, activePart, additionalFiles)
      setPlantResult(result)

      if (result.ready_for_disease_detection && result.predicted_plant?.plant_name) {
        setConfirmedCropSelection(result.predicted_plant.plant_name)
        showToast(
          `Verified as ${result.predicted_plant.plant_name}. Running disease screening…`,
          'success',
        )
        await runDiseasePipeline(undefined, activePart, true)
      } else {
        // Pre-select BioCLIP top guess only if it's in the disease-supported/experimental pool; otherwise let farmer choose cleanly
        const guess = result.predicted_plant?.plant_name
        if (
          guess &&
          (supportedCropNames.includes(guess) || experimentalCropNames.includes(guess))
        ) {
          setConfirmedCropSelection(guess)
        }
        showToast(t.recovery.uncertainTitle, 'info')
      }
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      const msg = getFriendlyErrorMessage(apiErr, language)
      setErrorMessage(msg)
      setLastFailedAction('identify')
      showToast(msg, 'error')
    } finally {
      setIsIdentifying(false)
    }
  }

  const canRunDiseaseDetection = Boolean(
    file &&
      plantResult &&
      plantResult.status === 'identified' &&
      plantResult.ready_for_disease_detection === true,
  )

  const identifiedPlantName = plantResult?.predicted_plant?.plant_name ?? null
  const supportedCropNames = supportedInfo?.model_info.supported_crops ?? []
  const experimentalCropNames = supportedInfo?.model_info.experimental_crops ?? []
  const unsupportedCropNames = supportedInfo?.model_info.unsupported_crops ?? []
  const identifiedCropTier = (() => {
    if (!identifiedPlantName || !supportedInfo) return null
    const reg = supportedInfo.model_info.crop_support_registry
    if (reg) {
      const exactKey = Object.keys(reg).find(
        (k) => k.toLowerCase() === identifiedPlantName.toLowerCase(),
      )
      if (exactKey) return reg[exactKey]
    }
    if (supportedCropNames.some((c) => c.toLowerCase() === identifiedPlantName.toLowerCase())) {
      return 'supported'
    }
    if (experimentalCropNames.some((c) => c.toLowerCase() === identifiedPlantName.toLowerCase())) {
      return 'experimental'
    }
    if (unsupportedCropNames.some((c) => c.toLowerCase() === identifiedPlantName.toLowerCase())) {
      return 'unsupported'
    }
    return null
  })()
  const cropKnownExperimental = Boolean(
    canRunDiseaseDetection && identifiedCropTier === 'experimental',
  )
  const cropKnownUnsupported = Boolean(
    canRunDiseaseDetection &&
      identifiedPlantName &&
      (identifiedCropTier === 'unsupported' ||
        (identifiedCropTier === null &&
          supportedCropNames.length > 0 &&
          !supportedCropNames.some((c) => c.toLowerCase() === identifiedPlantName.toLowerCase()) &&
          !experimentalCropNames.some(
            (c) => c.toLowerCase() === identifiedPlantName.toLowerCase(),
          ))),
  )

  const runDiseasePipeline = async (
    farmerConfirmedCrop?: string,
    partOverride?: PlantPartHint,
    bypassPrecheckState = false,
  ) => {
    // Safety guardrail: NEVER execute disease detection unless Stage 1 passed OR farmer explicitly selected crop
    if (!file) return
    if (!bypassPrecheckState && !canRunDiseaseDetection && !farmerConfirmedCrop) return

    setIsDetecting(true)
    setErrorMessage(null)
    setLastFailedAction(null)

    try {
      const result = await detectDisease(file, {
        plantPart: partOverride ?? plantPart,
        language,
        includeGuidance,
        explainWithAi,
        locationName: locationName.trim() || undefined,
        latitude: gpsCoords?.lat ?? null,
        longitude: gpsCoords?.lon ?? null,
        additionalFiles,
        farmerConfirmedCrop: farmerConfirmedCrop || undefined,
        observedSymptoms: observedSymptoms.trim() || undefined,
      })
      setDiseaseResult(result)
      if (result.plant_identification) {
        setPlantResult(result.plant_identification)
      }

      // Persist full diagnosis report & photo safely into farmer DB history
      void saveServerDiagnosis({
        file,
        filename: file.name,
        farmId: activeFarm?.id ?? null,
        report: result,
      }).catch(() => {
        // Non-blocking: diagnosis output still renders if history save fails
      })

      showToast(
        result.status === 'healthy_detected'
          ? 'Analysis complete: foliage appears healthy.'
          : result.advisory_mode
            ? 'Zero-shot BioCLIP screening and NIPHM advisory complete.'
            : 'Disease screening complete.',
        result.status === 'healthy_detected' || result.advisory_mode ? 'success' : 'info',
      )
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      const msg = getFriendlyErrorMessage(apiErr, language)
      setErrorMessage(msg)
      setLastFailedAction('detect')
      showToast(msg, 'error')
    } finally {
      setIsDetecting(false)
    }
  }

  const handleDetectDisease = async (farmerConfirmedCrop?: string) => {
    await runDiseasePipeline(farmerConfirmedCrop, undefined, false)
  }

  const isBusy = isIdentifying || isDetecting

  const step1Done = Boolean(plantResult && plantResult.ready_for_disease_detection)
  const step2Done = Boolean(diseaseResult)

  return (
    <div className="space-y-6 animate-fade-up">
      {/* Header & Workflow Stepper */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
        <div>
          <h2 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 dark:text-white">
            Plant Identification & Disease Detection
          </h2>
          <p className="mt-1 text-sm text-charcoal-500 dark:text-emerald-200/75">
            Strict two-stage workflow: species verification runs first, and disease detection unlocks
            only when plant identification is reliable.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 ${
              file
                ? 'bg-mint-100 text-forest-800 dark:bg-emerald-900/60 dark:text-emerald-200'
                : 'bg-forest-800 text-white dark:bg-leaf-600'
            }`}
          >
            {file ? <CheckCircle2 className="h-3.5 w-3.5" /> : <span>1</span>}
            Upload Photo
          </span>
          <span className="text-charcoal-400">→</span>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 ${
              step1Done
                ? 'bg-mint-100 text-forest-800 dark:bg-emerald-900/60 dark:text-emerald-200'
                : file
                  ? 'bg-forest-800 text-white dark:bg-leaf-600'
                  : 'bg-white text-charcoal-500 ring-1 ring-[#DCE7DD] dark:bg-[#111c16] dark:text-emerald-200/60 dark:ring-emerald-950'
            }`}
          >
            {step1Done ? <CheckCircle2 className="h-3.5 w-3.5" /> : <span>2</span>}
            Identify Plant
          </span>
          <span className="text-charcoal-400">→</span>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 ${
              step2Done
                ? 'bg-mint-100 text-forest-800 dark:bg-emerald-900/60 dark:text-emerald-200'
                : canRunDiseaseDetection
                  ? 'bg-forest-800 text-white dark:bg-leaf-600'
                  : 'bg-white text-charcoal-500 ring-1 ring-[#DCE7DD] dark:bg-[#111c16] dark:text-emerald-200/60 dark:ring-emerald-950'
            }`}
          >
            {step2Done ? (
              <CheckCircle2 className="h-3.5 w-3.5" />
            ) : !canRunDiseaseDetection ? (
              <Lock className="h-3 w-3" />
            ) : (
              <span>3</span>
            )}
            Disease Check
          </span>
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Upload & Controls */}
        <div className="space-y-5 lg:col-span-5">
          <Card className="space-y-5">
            <ImageDropzone
              file={file}
              previewUrl={previewUrl}
              isBusy={isBusy}
              onFileSelect={handleFileSelect}
              onFileClear={handleFileClear}
              onValidationError={(msg) => {
                setErrorMessage(msg)
                showToast(msg, 'error')
              }}
            />

            {/* Optional Multi-Angle / Multi-Leaf Support */}
            {file && (
              <div className="space-y-2 rounded-xl border border-dashed border-[#C7D8C9] bg-mint-50/40 p-3 dark:border-emerald-900 dark:bg-[#0e1913]">
                <input
                  ref={extraInputRef}
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    handleAddExtraFiles(e.target.files)
                    e.target.value = ''
                  }}
                />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-charcoal-700 dark:text-emerald-200/80">
                    <Camera className="h-3.5 w-3.5 text-forest-700 dark:text-mint-300" />
                    Additional plant angles ({additionalFiles.length}/3)
                  </span>
                  {additionalFiles.length < 3 && (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => extraInputRef.current?.click()}
                      className="inline-flex items-center gap-1 rounded-lg bg-white px-2.5 py-1 text-[11px] font-semibold text-forest-800 shadow-xs hover:bg-mint-100 dark:bg-[#14231b] dark:text-mint-300"
                    >
                      <Plus className="h-3 w-3" />
                      {t.recovery.addExtraPhoto}
                    </button>
                  )}
                </div>
                {additionalFiles.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {additionalFiles.map((extra, idx) => (
                      <span
                        key={`${extra.name}-${idx}`}
                        className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[11px] text-charcoal-700 dark:bg-[#111c16] dark:text-emerald-100"
                      >
                        <span className="max-w-[120px] truncate">{extra.name}</span>
                        <button
                          type="button"
                          onClick={() => {
                            setAdditionalFiles((prev) => prev.filter((_, i) => i !== idx))
                            resetResults()
                          }}
                          className="text-charcoal-400 hover:text-red-600"
                          aria-label={`Remove ${extra.name}`}
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="grid gap-4 sm:grid-cols-2">
              <Select
                id="plant-part"
                label="Visible plant part"
                value={plantPart}
                disabled={isBusy}
                onChange={(e) => {
                  setPlantPart(e.target.value as PlantPartHint)
                  resetResults()
                }}
              >
                {PLANT_PART_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </Select>

              <Select
                id="guidance-language"
                label="Guidance language"
                value={language}
                disabled={isBusy}
                onChange={(e) => {
                  const nextLang = e.target.value as SupportedLanguage
                  setLanguage(nextLang)
                  updateSettings({ language: nextLang })
                }}
              >
                <option value="en">English</option>
                <option value="hi">हिन्दी (Hindi)</option>
                <option value="te">తెలుగు (Telugu)</option>
              </Select>
            </div>

            <Select
              id="known-crop-fallback"
              label="Crop name (optional — supports all 32 catalog crops)"
              value={confirmedCropSelection}
              disabled={isBusy}
              onChange={(e) => setConfirmedCropSelection(e.target.value)}
            >
              <option value="">Auto-detect only (let BioCLIP verify first)</option>
              {supportedCropNames.length > 0 && (
                <optgroup label="Verified Visual Model (7)">
                  {supportedCropNames.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </optgroup>
              )}
              {experimentalCropNames.length > 0 && (
                <optgroup label="Experimental Visual Model (7)">
                  {experimentalCropNames.map((name) => (
                    <option key={name} value={name}>
                      {name} (Verify with KVK)
                    </option>
                  ))}
                </optgroup>
              )}
              <optgroup label="Zero-Shot + NIPHM Screening (18)">
                {BIOCLIP_CROP_CATALOG.filter(
                  (c) =>
                    !supportedCropNames.includes(c.plantName) &&
                    !experimentalCropNames.includes(c.plantName),
                ).map((c) => (
                  <option key={c.plantName} value={c.plantName}>
                    {c.plantName}
                  </option>
                ))}
              </optgroup>
            </Select>

            {/* Optional quick-pick symptom chips & free text */}
            <div className="space-y-2 rounded-xl border border-[#E3ECE4] bg-canvas p-3.5 dark:border-emerald-950 dark:bg-[#0e1712]">
              <label
                htmlFor="observed-symptoms-input"
                className="block text-xs font-semibold text-charcoal-700 dark:text-emerald-100"
              >
                Observed symptoms (optional — refines BioCLIP + NIPHM advice)
              </label>
              <div className="flex flex-wrap gap-1.5">
                {QUICK_SYMPTOM_CHIPS.map((chip) => {
                  const selected = observedSymptoms.toLowerCase().includes(chip.toLowerCase())
                  return (
                    <button
                      key={chip}
                      type="button"
                      disabled={isBusy}
                      onClick={() => {
                        setObservedSymptoms((prev) => {
                          const parts = prev
                            .split(',')
                            .map((s) => s.trim())
                            .filter(Boolean)
                          const exists = parts.some(
                            (s) => s.toLowerCase() === chip.toLowerCase(),
                          )
                          const next = exists
                            ? parts.filter((s) => s.toLowerCase() !== chip.toLowerCase())
                            : [...parts, chip]
                          return next.join(', ')
                        })
                      }}
                      className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                        selected
                          ? 'border-forest-700 bg-forest-800 text-white dark:bg-leaf-600'
                          : 'border-[#D5E2D6] bg-white text-charcoal-700 hover:bg-mint-50 dark:border-emerald-900 dark:bg-[#111c16] dark:text-emerald-200'
                      }`}
                    >
                      {selected ? '✓ ' : '+ '}
                      {chip}
                    </button>
                  )
                })}
              </div>
              <input
                id="observed-symptoms-input"
                type="text"
                value={observedSymptoms}
                disabled={isBusy}
                onChange={(e) => setObservedSymptoms(e.target.value)}
                placeholder="e.g., white powdery spots on upper leaf surface"
                className="w-full rounded-lg border border-[#DCE7DD] bg-white px-2.5 py-1.5 text-xs text-charcoal-900 outline-none focus:border-forest-700 dark:border-emerald-900 dark:bg-[#0b130f] dark:text-white"
              />
            </div>

            {/* Stage 2 options */}
            <div className="space-y-2.5 rounded-xl border border-[#E3ECE4] bg-canvas p-3.5 dark:border-emerald-950 dark:bg-[#0e1712]">
              <p className="text-xs font-semibold text-charcoal-700 dark:text-emerald-100">
                Stage 2 Guidance Options
              </p>
              <label className="flex cursor-pointer items-center gap-2.5 text-xs text-charcoal-600 dark:text-emerald-200/80">
                <input
                  type="checkbox"
                  checked={includeGuidance}
                  onChange={(e) => setIncludeGuidance(e.target.checked)}
                  disabled={isBusy}
                  className="rounded border-[#CBD8CD] text-forest-800"
                />
                <span>Retrieve RAG-grounded agricultural guidance & references</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2.5 text-xs text-charcoal-600 dark:text-emerald-200/80">
                <input
                  type="checkbox"
                  checked={explainWithAi}
                  onChange={(e) => setExplainWithAi(e.target.checked)}
                  disabled={isBusy || !includeGuidance}
                  className="rounded border-[#CBD8CD] text-forest-800"
                />
                <span className="inline-flex items-center gap-1">
                  <Sparkles className="h-3 w-3 text-leaf-600 dark:text-mint-300" />
                  Explain retrieved guidance with Groq AI (optional)
                </span>
              </label>

              {/* Optional Local Weather Context (Section 5 — never blocks diagnosis) */}
              <div className="space-y-1.5 border-t border-[#DCE7DD] pt-2.5 dark:border-emerald-950">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="weather-location"
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-charcoal-700 dark:text-emerald-100"
                  >
                    <MapPin className="h-3 w-3 text-forest-700 dark:text-mint-300" />
                    Location for local weather (optional)
                  </label>
                  <button
                    type="button"
                    disabled={isBusy || gpsLoading}
                    onClick={() => {
                      if (!('geolocation' in navigator)) {
                        showToast('Browser geolocation is unavailable; enter a town/district manually.', 'info')
                        return
                      }
                      setGpsLoading(true)
                      navigator.geolocation.getCurrentPosition(
                        (pos) => {
                          setGpsCoords({
                            lat: Number(pos.coords.latitude.toFixed(4)),
                            lon: Number(pos.coords.longitude.toFixed(4)),
                          })
                          if (!locationName.trim()) {
                            setLocationName(`GPS (${pos.coords.latitude.toFixed(2)}, ${pos.coords.longitude.toFixed(2)})`)
                          }
                          setGpsLoading(false)
                          showToast('GPS coordinates attached for Section 5 weather context.', 'success')
                        },
                        () => {
                          setGpsLoading(false)
                          showToast('Location permission denied or unavailable; weather will use manual town if entered.', 'info')
                        },
                        { timeout: 6000 },
                      )
                    }}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold text-forest-700 hover:bg-mint-100 dark:text-mint-300 dark:hover:bg-emerald-900/40"
                  >
                    <Navigation className="h-3 w-3" />
                    {gpsLoading ? 'Locating…' : gpsCoords ? 'GPS Active' : 'Use GPS'}
                  </button>
                </div>
                <div className="flex gap-1.5">
                  <input
                    id="weather-location"
                    type="text"
                    value={locationName}
                    onChange={(e) => {
                      setLocationName(e.target.value)
                      if (gpsCoords) setGpsCoords(null)
                    }}
                    placeholder="e.g., Guntur, Andhra Pradesh"
                    disabled={isBusy}
                    className="w-full rounded-lg border border-[#DCE7DD] bg-white px-2.5 py-1.5 text-xs text-charcoal-900 outline-none focus:border-forest-700 dark:border-emerald-900 dark:bg-[#0b130f] dark:text-white"
                  />
                  {(locationName || gpsCoords) && (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => {
                        setLocationName('')
                        setGpsCoords(null)
                      }}
                      className="rounded-lg border border-[#DCE7DD] px-2 text-[11px] text-charcoal-500 hover:bg-mint-50 dark:border-emerald-900 dark:text-emerald-200/70"
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Action buttons */}
            <div className="space-y-2.5">
              <Button
                className="w-full"
                size="lg"
                disabled={!file || isBusy}
                loading={isIdentifying || (isDetecting && !plantResult)}
                leftIcon={<ScanSearch className="h-5 w-5" />}
                onClick={() => void handleIdentify()}
              >
                {isIdentifying
                  ? 'Identifying Plant…'
                  : isDetecting && !plantResult
                    ? 'Analyzing Plant & Disease…'
                    : plantResult
                      ? 'Re-run Plant & Disease Check'
                      : '1. Analyze & Diagnose Plant'}
              </Button>

              <Button
                variant={canRunDiseaseDetection || confirmedCropSelection ? 'secondary' : 'outline'}
                className="w-full"
                size="lg"
                disabled={(!canRunDiseaseDetection && !confirmedCropSelection) || !file || isBusy}
                loading={isDetecting}
                leftIcon={
                  canRunDiseaseDetection || confirmedCropSelection ? (
                    <Microscope className="h-5 w-5" />
                  ) : (
                    <Lock className="h-4 w-4" />
                  )
                }
                onClick={() =>
                  void handleDetectDisease(
                    !canRunDiseaseDetection ? confirmedCropSelection : undefined,
                  )
                }
              >
                {isDetecting
                  ? 'Detecting Disease…'
                  : !plantResult && !confirmedCropSelection
                    ? '2. Disease Detection (Run Step 1 or Pick Crop)'
                    : !canRunDiseaseDetection && !confirmedCropSelection
                      ? '2. Select Crop Above or Confirm Below'
                      : !canRunDiseaseDetection && confirmedCropSelection
                        ? `2. Run Assisted Check (${confirmedCropSelection})`
                        : cropKnownUnsupported
                          ? `2. Run Zero-Shot Screening & Advisory (${identifiedPlantName})`
                          : cropKnownExperimental
                            ? `2. Run Experimental Disease Check (${identifiedPlantName})`
                            : `2. Run Disease Detection (${identifiedPlantName})`}
              </Button>

              {plantResult && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="w-full"
                  disabled={isBusy}
                  leftIcon={<RotateCcw className="h-3.5 w-3.5" />}
                  onClick={handleFileClear}
                >
                  Start New Analysis
                </Button>
              )}
            </div>

            {cropKnownExperimental && (
              <p className="rounded-xl border border-amber-200 bg-amber-50/90 px-3 py-2 text-xs leading-relaxed text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
                <strong>{identifiedPlantName}</strong> is in the{' '}
                <strong>experimental</strong> coverage tier. You can still run Stage 2, and the
                result will carry a KVK verification advisory.
              </p>
            )}

            {cropKnownUnsupported && (
              <p className="rounded-xl border border-emerald-200 bg-mint-50/70 px-3 py-2 text-xs leading-relaxed text-charcoal-700 dark:border-emerald-900 dark:bg-emerald-950/35 dark:text-emerald-200">
                <strong>{identifiedPlantName}</strong> uses{' '}
                <strong>Zero-Shot BioCLIP Visual Screening + NIPHM Advisory</strong> for symptom
                cues and 8-section management recommendations.
              </p>
            )}
          </Card>

          {/* Live Supported Disease Crops Card */}
          <Card className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-forest-700 dark:text-mint-300" />
                <h3 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
                  Disease Model Coverage (Live API)
                </h3>
              </div>
              <button
                type="button"
                onClick={() => void loadSupportedCrops()}
                className="rounded-lg p-1 text-charcoal-400 hover:bg-mint-100 hover:text-forest-800 dark:hover:bg-forest-900/50"
                title="Refresh /api/disease/supported-crops"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${supportedLoading ? 'animate-spin' : ''}`} />
              </button>
            </div>

            {supportedLoading ? (
              <div className="flex items-center gap-2 text-xs text-charcoal-500">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Fetching /api/disease/supported-crops…</span>
              </div>
            ) : supportedError ? (
              <div className="space-y-2 text-xs">
                <p className="text-amber-700 dark:text-amber-300">{supportedError}</p>
                <Button
                  variant="outline"
                  size="sm"
                  leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
                  onClick={() => void loadSupportedCrops()}
                >
                  Retry Connection
                </Button>
              </div>
            ) : supportedInfo ? (
              <div className="space-y-3 text-xs">
                <div className="flex flex-wrap items-center gap-2 text-charcoal-600 dark:text-emerald-200/80">
                  <Badge variant={supportedInfo.model_info.is_model_loaded ? 'green' : 'amber'}>
                    {supportedInfo.model_info.is_model_loaded ? 'Model Loaded' : 'Model Not Loaded'}
                  </Badge>
                  <span>
                    {supportedInfo.model_info.architecture} · {supportedInfo.model_info.class_count}{' '}
                    classes
                  </span>
                </div>

                <div className="space-y-1.5">
                  <p className="font-semibold text-forest-800 dark:text-mint-300">
                    Supported ({supportedCropNames.length})
                  </p>
                  {supportedCropNames.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {supportedCropNames.map((crop) => (
                        <Badge key={crop} variant="green">
                          {crop}
                        </Badge>
                      ))}
                    </div>
                  ) : (
                    <p className="text-charcoal-500">None listed.</p>
                  )}
                </div>

                {experimentalCropNames.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="font-semibold text-amber-800 dark:text-amber-300">
                      Experimental — Verify with KVK ({experimentalCropNames.length})
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {experimentalCropNames.map((crop) => (
                        <Badge key={crop} variant="amber">
                          {crop}
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}

                {unsupportedCropNames.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="font-semibold text-forest-700 dark:text-mint-300">
                      Zero-Shot + NIPHM Screening ({unsupportedCropNames.length})
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {unsupportedCropNames.map((crop) => (
                        <Badge key={crop} variant="slate">
                          {crop}
                        </Badge>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </Card>
        </div>

        {/* Right: Results Workspace */}
        <div className="space-y-5 lg:col-span-7">
          {errorMessage && (
            <div
              role="alert"
              className="flex flex-wrap items-start justify-between gap-3 rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-900 dark:border-red-800/80 dark:bg-red-950/50 dark:text-red-100"
            >
              <div className="flex min-w-0 items-start gap-3">
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600 dark:text-red-400" />
                <div className="space-y-1">
                  <p className="font-semibold">Unable to complete request</p>
                  <p>{errorMessage}</p>
                </div>
              </div>
              {lastFailedAction && file && !isBusy && (
                <Button
                  variant="outline"
                  size="sm"
                  leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
                  onClick={() =>
                    void (lastFailedAction === 'identify'
                      ? handleIdentify()
                      : handleDetectDisease(
                          !canRunDiseaseDetection ? confirmedCropSelection : undefined,
                        ))
                  }
                >
                  Retry
                </Button>
              )}
            </div>
          )}

          {!plantResult && !diseaseResult && !isBusy && (
            <Card className="flex min-h-[380px] flex-col items-center justify-center p-8 text-center">
              <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-mint-100 text-forest-800 dark:bg-forest-900/60 dark:text-mint-300">
                <Leaf className="h-8 w-8" />
              </div>
              <h3 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
                Ready for Plant Analysis
              </h3>
              <p className="mt-2 max-w-md text-sm leading-relaxed text-charcoal-500 dark:text-emerald-200/75">
                Upload a clear plant photograph on the left, select the visible plant part, and run{' '}
                <strong>Step 1: Analyze & Identify Plant</strong>. Disease detection only unlocks
                when BioCLIP verifies the crop reliably.
              </p>
              <div className="mt-6 grid w-full max-w-md gap-2.5 text-left text-xs text-charcoal-600 sm:grid-cols-2 dark:text-emerald-200/75">
                <div className="rounded-xl bg-mint-50 p-3 dark:bg-[#0e1913]">
                  <strong className="text-charcoal-900 dark:text-white">Best photo tips:</strong>
                  <p className="mt-1">Natural daylight, sharp focus, single leaf or clear symptom area.</p>
                </div>
                <div className="rounded-xl bg-mint-50 p-3 dark:bg-[#0e1913]">
                  <strong className="text-charcoal-900 dark:text-white">Safety guarantee:</strong>
                  <p className="mt-1">Uncertain plant IDs never proceed to disease classification.</p>
                </div>
              </div>
            </Card>
          )}

          {isIdentifying && !plantResult && (
            <Card className="flex min-h-[280px] flex-col items-center justify-center gap-3 p-8 text-center">
              <Loader2 className="h-10 w-10 animate-spin text-forest-700 dark:text-mint-300" />
              <p className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                Identifying plant species with BioCLIP…
              </p>
              <p className="max-w-sm text-xs text-charcoal-500 dark:text-emerald-200/70">
                Sending image to <code className="rounded bg-mint-100 px-1 py-0.5">/api/plant/identify</code>.
                CPU inference may take a few seconds.
              </p>
            </Card>
          )}

          {/* Top-placed Farmer Recovery & Assisted Crop Screening when BioCLIP is Uncertain */}
          {plantResult && !plantResult.ready_for_disease_detection && !diseaseResult && (
            <Card className="space-y-4 border-2 border-amber-300 bg-amber-50/80 shadow-sm dark:border-amber-700/80 dark:bg-amber-950/35">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
                <div className="space-y-1">
                  <h4 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
                    {t.recovery.uncertainTitle}
                  </h4>
                  <p className="text-xs leading-relaxed text-charcoal-700 dark:text-emerald-100/85">
                    {t.recovery.uncertainExplain}
                  </p>
                  <p className="text-xs text-charcoal-600 dark:text-emerald-200/75">
                    {t.recovery.multiPhotoHint}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                {file && plantPart !== 'whole_plant' && (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={isBusy}
                    onClick={() => void handleIdentify('whole_plant')}
                  >
                    {t.recovery.retryWholePlant}
                  </Button>
                )}
                {additionalFiles.length < 3 && (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={isBusy}
                    leftIcon={<Plus className="h-3.5 w-3.5" />}
                    onClick={() => extraInputRef.current?.click()}
                  >
                    {t.recovery.addExtraPhoto}
                  </Button>
                )}
              </div>

              <div className="space-y-2.5 border-t border-amber-200/80 pt-3 dark:border-amber-800/50">
                <p className="text-xs font-bold text-charcoal-900 dark:text-white">
                  {t.recovery.confirmCropTitle}
                </p>
                <p className="text-[11px] leading-relaxed text-amber-900 dark:text-amber-200">
                  {t.recovery.confirmCropWarning}
                </p>
                {/* Quick one-click chips for top supported disease-model crops */}
                <div className="flex flex-wrap gap-1.5">
                  {(supportedCropNames.length > 0
                    ? supportedCropNames
                    : ['Tomato', 'Chilli', 'Cotton', 'Groundnut', 'Black Gram', 'Sugarcane', 'Citrus']
                  ).map((cropName) => (
                    <button
                      key={cropName}
                      type="button"
                      disabled={isBusy}
                      onClick={() => {
                        setConfirmedCropSelection(cropName)
                        void handleDetectDisease(cropName)
                      }}
                      className={`rounded-full border px-2.5 py-1 text-[11px] font-semibold transition ${
                        confirmedCropSelection === cropName
                          ? 'border-forest-700 bg-forest-800 text-white dark:bg-leaf-600'
                          : 'border-amber-300 bg-white text-charcoal-800 hover:border-forest-700 hover:bg-mint-50 dark:border-amber-800 dark:bg-[#111c16] dark:text-emerald-100'
                      }`}
                    >
                      {cropName}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap items-end gap-2.5">
                  <div className="min-w-[210px] flex-1">
                    <Select
                      id="confirm-crop-select"
                      value={confirmedCropSelection}
                      onChange={(e) => setConfirmedCropSelection(e.target.value)}
                    >
                      <option value="">-- Or pick any crop from catalog --</option>
                      {supportedCropNames.length > 0 && (
                        <optgroup label="Verified Visual Model (7)">
                          {supportedCropNames.map((name) => (
                            <option key={name} value={name}>
                              {name}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {experimentalCropNames.length > 0 && (
                        <optgroup label="Experimental Visual Model (7)">
                          {experimentalCropNames.map((name) => (
                            <option key={name} value={name}>
                              {name} (Verify with KVK)
                            </option>
                          ))}
                        </optgroup>
                      )}
                      <optgroup label="Zero-Shot + NIPHM Screening (18)">
                        {BIOCLIP_CROP_CATALOG.filter(
                          (c) =>
                            !supportedCropNames.includes(c.plantName) &&
                            !experimentalCropNames.includes(c.plantName),
                        ).map((c) => (
                          <option key={c.plantName} value={c.plantName}>
                            {c.plantName} ({c.scientificName})
                          </option>
                        ))}
                      </optgroup>
                    </Select>
                  </div>
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={!confirmedCropSelection || isBusy}
                    loading={isDetecting}
                    onClick={() => void handleDetectDisease(confirmedCropSelection)}
                  >
                    {t.recovery.confirmCropBtn}
                  </Button>
                </div>
              </div>
            </Card>
          )}

          {isDetecting && (
            <Card className="flex flex-col items-center justify-center gap-3 p-8 text-center">
              <Loader2 className="h-9 w-9 animate-spin text-forest-700 dark:text-mint-300" />
              <p className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                Running crop-conditioned disease detection…
              </p>
              <p className="max-w-sm text-xs text-charcoal-500 dark:text-emerald-200/70">
                Checking trained classes for {confirmedCropSelection || identifiedPlantName || 'selected crop'} and retrieving NIPHM RAG guidance.
              </p>
            </Card>
          )}

          {diseaseResult && (
            <DiseaseResultPanel
              result={diseaseResult}
              previewUrl={previewUrl}
              language={language}
              onRetryDetection={
                canRunDiseaseDetection || diseaseResult.identified_crop
                  ? () =>
                      void runDiseasePipeline(
                        diseaseResult.crop_identification_source === 'farmer_confirmed'
                          ? diseaseResult.identified_crop || undefined
                          : undefined,
                        undefined,
                        true,
                      )
                  : undefined
              }
            />
          )}

          {plantResult && (
            <PlantResultPanel
              result={plantResult}
              language={language}
              assistedScreeningCompleted={Boolean(
                diseaseResult && diseaseResult.crop_identification_source === 'farmer_confirmed',
              )}
              onRetryWholePlant={
                file && !isBusy && plantPart !== 'whole_plant'
                  ? () => void handleIdentify('whole_plant')
                  : undefined
              }
              onUploadNew={!isBusy ? handleFileClear : undefined}
            />
          )}

          {/* Photo Quality Diagnostics Banner */}
          {plantResult?.image_quality && (
            <Card className="space-y-2 border border-[#DCE7DD] p-4 dark:border-emerald-950">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Camera className="h-4 w-4 text-forest-700 dark:text-mint-300" />
                  <Badge
                    variant={
                      plantResult.image_quality.quality_status === 'good'
                        ? 'green'
                        : plantResult.image_quality.quality_status === 'fair'
                          ? 'amber'
                          : 'red'
                    }
                  >
                    {t.quality[plantResult.image_quality.quality_status]}
                  </Badge>
                </div>
                {plantResult.images_analyzed_count && plantResult.images_analyzed_count > 1 && (
                  <span className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                    Analyzed {plantResult.images_analyzed_count} views together
                  </span>
                )}
              </div>
              {plantResult.image_quality.warnings.length > 0 && (
                <ul className="list-disc space-y-1 pl-5 text-xs text-amber-800 dark:text-amber-200">
                  {plantResult.image_quality.warnings.map((w) => (
                    <li key={w}>{t.quality.warnings[w] || w}</li>
                  ))}
                </ul>
              )}
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
