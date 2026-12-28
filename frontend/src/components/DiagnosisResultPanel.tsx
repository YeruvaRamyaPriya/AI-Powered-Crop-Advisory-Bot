import { useEffect, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Globe2,
  Leaf,
  Loader2,
  MessageSquarePlus,
  Microscope,
  PackageCheck,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Volume2,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useSpeechSynthesis } from '../hooks/useSpeechSynthesis'
import {
  ApiClientError,
  createRecommendation,
  deleteRecommendation,
  listMatchingVerifiedProducts,
  listRecommendations,
  sendChatMessage,
  type ProductRecommendationRecord,
  type ProductRecord,
} from '../services'
import type {
  ChatMessageResponse,
  DiseaseDetectResponse,
  PlantIdentificationResponse,
  SupportedLanguage,
} from '../types/api'
import { DIAGNOSIS_I18N } from '../utils/diagnosisI18n'
import { formatPercent, formatScore } from '../utils/formatters'
import { Badge } from './ui/Badge'
import { Button } from './ui/Button'
import { Card } from './ui/Card'

const SUMMARY_LABELS: Record<
  SupportedLanguage,
  {
    heading: string
    plant: string
    disease: string
    confidence: string
    quickRecommendation: string
    suggestion: string
    healthy: string
    inconclusive: string
    unsupported: string
    unclear: string
    listen: string
    stop: string
  }
> = {
  en: {
    heading: 'Diagnosis Summary',
    plant: 'Plant',
    disease: 'Disease',
    confidence: 'Confidence',
    quickRecommendation: 'Quick Recommendation',
    suggestion: 'Suggestion',
    healthy: 'Healthy',
    inconclusive: 'Inconclusive',
    unsupported: 'Unsupported Crop',
    unclear: 'Unclear Plant Photo',
    listen: 'Listen',
    stop: 'Stop',
  },
  hi: {
    heading: 'निदान सारांश',
    plant: 'पौधा',
    disease: 'रोग',
    confidence: 'विश्वास',
    quickRecommendation: 'त्वरित सुझाव',
    suggestion: 'सुझाव',
    healthy: 'स्वस्थ',
    inconclusive: 'अनिश्चित',
    unsupported: 'असमर्थित फसल',
    unclear: 'अस्पष्ट फोटो',
    listen: 'सुनें',
    stop: 'रोकें',
  },
  te: {
    heading: 'నిర్ధారణ సారాంశం',
    plant: 'మొక్క',
    disease: 'తెగులు',
    confidence: 'నమ్మకం',
    quickRecommendation: 'తక్షణ సూచన',
    suggestion: 'సూచన',
    healthy: 'ఆరోగ్యకరమైనది',
    inconclusive: 'అనిశ్చితం',
    unsupported: 'మద్దతు లేని పంట',
    unclear: 'అస్పష్ట ఫోటో',
    listen: 'వినండి',
    stop: 'ఆపండి',
  },
}

function getFallbackQuickRecommendation(
  result: DiseaseDetectResponse,
  language: SupportedLanguage,
): string {
  const crop = result.identified_crop || ''
  if (result.status === 'healthy_detected' || result.predicted_disease?.is_healthy) {
    if (language === 'hi') {
      return `नियमित रूप से ${crop || 'फसल'} की पत्तियां जांचें और जड़ के पास संतुलित सिंचाई जारी रखें।`
    }
    if (language === 'te') {
      return `${crop || 'పంట'} ఆకులను తరచుగా పరిశీలించి మొదలు వద్ద సమతుల్యంగా నీరు పోయండి.`
    }
    return `Keep checking ${crop || 'your crop'} leaves regularly and maintain balanced soil-level watering.`
  }
  if (result.status === 'unsupported_crop') {
    if (language === 'hi') {
      return `${crop || 'इस फसल'} की जांच के लिए स्थानीय कृषि विज्ञान केंद्र से सलाह लें।`
    }
    if (language === 'te') {
      return `${crop || 'ఈ పంట'} పరీక్ష కోసం స్థానిక కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.`
    }
    return `Consult your local KVK for guidance specific to ${crop || 'this crop'}.`
  }
  if (result.status === 'uncertain_disease' || result.status === 'plant_identification_uncertain') {
    if (language === 'hi') {
      return 'प्रभावित पत्ती के ऊपर व नीचे की साफ फोटो दोबारा लें और बिना पुष्टि स्प्रे न करें।'
    }
    if (language === 'te') {
      return 'దెబ్బతిన్న ఆకు పైభాగం, కింది భాగాన్ని స్పష్టంగా ఫోటో తీసి, నిర్ధారణ లేకుండా మందు వాడకండి.'
    }
    return 'Retake a sharp daylight close-up of both leaf sides before applying any treatment.'
  }
  if (language === 'hi') {
    return `प्रभावित ${crop || 'पौधे की'} पत्तियां हटाएं और पानी केवल जड़ के पास दें।`
  }
  if (language === 'te') {
    return `దెబ్బతిన్న ${crop || 'మొక్క'} ఆకులను తొలగించి మొదలు వద్దనే నీరు పోయండి.`
  }
  return `Remove affected ${crop || 'plant'} leaves and water at the soil base to keep foliage dry.`
}



export function PlantResultPanel({
  result,
  language = 'en',
  assistedScreeningCompleted = false,
  onRetryWholePlant,
  onUploadNew,
}: {
  result: PlantIdentificationResponse
  language?: SupportedLanguage
  assistedScreeningCompleted?: boolean
  onRetryWholePlant?: () => void
  onUploadNew?: () => void
}) {
  const ui = DIAGNOSIS_I18N[language] ?? DIAGNOSIS_I18N.en
  const isReliable = result.status === 'identified' && result.ready_for_disease_detection
  const candidates = [
    ...(result.predicted_plant ? [result.predicted_plant] : []),
    ...result.alternative_predictions,
  ]

  const chartData = candidates.map((c) => ({
    name: c.plant_name,
    score: Number((c.confidence * 100).toFixed(1)),
    similarity: c.similarity_score,
  }))

  return (
    <Card className="space-y-5 animate-fade-up">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Leaf className="h-5 w-5 text-forest-700 dark:text-mint-300" />
            <h2 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
              Stage 1: Plant Species Identification
            </h2>
          </div>
          <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
            Model: {result.model_info.model_name} ({result.model_info.model_version}) · Device:{' '}
            {result.model_info.device}
          </p>
        </div>

        {isReliable ? (
          <Badge variant="green">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Verified for Disease Check
          </Badge>
        ) : result.status === 'model_not_ready' ? (
          <Badge variant="red">
            <AlertOctagon className="h-3.5 w-3.5" />
            Model Not Ready
          </Badge>
        ) : (
          <Badge variant="amber">
            <AlertTriangle className="h-3.5 w-3.5" />
            Low Confidence / Uncertain
          </Badge>
        )}
      </div>

      {/* Primary prediction box */}
      {result.predicted_plant ? (
        <div
          className={`rounded-2xl border p-4 sm:p-5 ${
            isReliable
              ? 'border-emerald-200 bg-mint-50/70 dark:border-emerald-800/70 dark:bg-emerald-950/35'
              : 'border-amber-200 bg-amber-50/70 dark:border-amber-800/70 dark:bg-amber-950/30'
          }`}
        >
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/70">
                {isReliable ? 'Identified Plant Species' : 'Uncertain Top Candidate (Not Verified)'}
              </p>
              <h3 className="mt-1 font-display text-2xl font-extrabold text-charcoal-900 dark:text-white">
                {result.predicted_plant.plant_name}
              </h3>
              {result.predicted_plant.scientific_name && (
                <p className="text-sm italic text-charcoal-500 dark:text-emerald-200/75">
                  {result.predicted_plant.scientific_name}
                </p>
              )}
            </div>

            <div className="text-left sm:text-right">
              <p className="text-xs font-medium text-charcoal-500 dark:text-emerald-200/70">
                Relative Softmax Score
              </p>
              <p
                className={`font-display text-2xl font-extrabold ${
                  isReliable ? 'text-forest-800 dark:text-mint-300' : 'text-amber-700 dark:text-amber-300'
                }`}
              >
                {formatPercent(result.predicted_plant.confidence)}
              </p>
              {result.predicted_plant.similarity_score !== undefined &&
                result.predicted_plant.similarity_score !== null && (
                  <p className="text-xs text-charcoal-500 dark:text-emerald-200/65">
                    Raw BioCLIP similarity: {formatScore(result.predicted_plant.similarity_score)}
                  </p>
                )}
            </div>
          </div>

          <p className="mt-3 text-sm leading-relaxed text-charcoal-700 dark:text-emerald-100/85">
            {result.message}
          </p>
        </div>
      ) : (
        <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 text-sm text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-100">
          <p className="font-semibold">No reliable plant match found</p>
          <p className="mt-1">{result.message}</p>
        </div>
      )}

      {/* Uncertainty explanation + safe retake controls */}
      {!isReliable && !assistedScreeningCompleted && (
        <div className="space-y-3 rounded-xl border border-amber-200 bg-amber-50/85 p-4 text-xs text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
          <div className="flex items-center gap-2 font-semibold">
            <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>{ui.uncertaintyBannerTitle}</span>
          </div>
          <p className="leading-relaxed">
            {result.low_confidence_guidance ||
              'Plant species identification did not pass all confidence and similarity gates. Upload a clearer photo before running disease detection.'}
          </p>
          {result.uncertainty_reasons.length > 0 && (
            <ul className="list-disc space-y-1.5 pl-5">
              {result.uncertainty_reasons.map((reason, idx) => (
                <li key={idx}>
                  <span className="font-semibold">{ui.reasonDescriptions[reason] || reason.replace(/_/g, ' ')}</span>
                </li>
              ))}
            </ul>
          )}

          {(onRetryWholePlant || onUploadNew) && (
            <div className="flex flex-wrap gap-2 pt-1">
              {onRetryWholePlant && (
                <Button variant="outline" size="sm" leftIcon={<RefreshCw className="h-3.5 w-3.5" />} onClick={onRetryWholePlant}>
                  {ui.switchWholePlantBtn}
                </Button>
              )}
              {onUploadNew && (
                <Button variant="ghost" size="sm" leftIcon={<RotateCcw className="h-3.5 w-3.5" />} onClick={onUploadNew}>
                  {ui.uploadClearerBtn}
                </Button>
              )}
            </div>
          )}
        </div>
      )}

      {/* Chart of top candidates */}
      {chartData.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/65">
            Top Candidate Comparison (Relative Softmax %)
          </h4>
          <div className="h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ left: 8, right: 20, top: 4, bottom: 4 }}>
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fontSize: 11, fill: '#6E8076' }}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={100}
                  tick={{ fontSize: 12, fill: '#36473E' }}
                />
                <Tooltip
                  formatter={(value: number) => [`${value.toFixed(1)}%`, 'Relative score']}
                  contentStyle={{
                    borderRadius: '12px',
                    border: '1px solid #DCE7DD',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="score" radius={[0, 8, 8, 0]} barSize={22}>
                  {chartData.map((_, idx) => (
                    <Cell
                      key={idx}
                      fill={idx === 0 ? (isReliable ? '#14532D' : '#D97706') : '#86C18F'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Scoring & calibration disclaimer */}
      <div className="rounded-xl border border-[#E3ECE4] bg-canvas p-3 text-[11px] leading-relaxed text-charcoal-500 dark:border-emerald-950 dark:bg-[#0e1712] dark:text-emerald-200/65">
        <div className="flex flex-wrap gap-x-4 gap-y-1 font-medium text-charcoal-700 dark:text-emerald-100/85">
          <span>Confidence gate: {formatPercent(result.confidence_threshold, 0)}</span>
          {result.scoring_details?.similarity_margin !== undefined &&
            result.scoring_details?.similarity_margin !== null && (
              <span>Top-1/Top-2 margin: {formatScore(result.scoring_details.similarity_margin)}</span>
            )}
          {result.scoring_details?.out_of_catalog_suspected && (
            <span className="font-semibold text-amber-700 dark:text-amber-300">
              Out-of-catalog suspected
            </span>
          )}
        </div>
        <p className="mt-1">
          {result.scoring_details?.probability_calibration_notice || result.threshold_note}
        </p>
      </div>
    </Card>
  )
}

export function DiseaseResultPanel({
  result,
  previewUrl,
  language = 'en',
  diagnosisId,
  onRetryDetection,
}: {
  result: DiseaseDetectResponse
  previewUrl?: string | null
  language?: SupportedLanguage
  diagnosisId?: string
  onRetryDetection?: () => void
}) {
  const effectiveLang: SupportedLanguage =
    result.agricultural_guidance?.language ?? language ?? 'en'
  const ui = DIAGNOSIS_I18N[effectiveLang] ?? DIAGNOSIS_I18N.en
  const tts = useSpeechSynthesis(effectiveLang)

  const [followUpInput, setFollowUpInput] = useState('')
  const [followUpLoading, setFollowUpLoading] = useState(false)
  const [followUpError, setFollowUpError] = useState<string | null>(null)
  const [followUpHistory, setFollowUpHistory] = useState<
    Array<{ question: string; response: ChatMessageResponse }>
  >([])
  const [matchingProducts, setMatchingProducts] = useState<ProductRecord[]>([])
  const [savedRecs, setSavedRecs] = useState<ProductRecommendationRecord[]>([])
  const [productsLoading, setProductsLoading] = useState(false)
  const [recActionError, setRecActionError] = useState<string | null>(null)

  const cropForMatching = result.identified_crop || ''
  const diseaseForMatching = result.predicted_disease?.disease_name || ''
  const isHealthyResult = result.status === 'healthy_detected' || Boolean(result.predicted_disease?.is_healthy)

  useEffect(() => {
    let active = true
    if (!cropForMatching || isHealthyResult) {
      setMatchingProducts([])
      setSavedRecs([])
      return
    }
    setProductsLoading(true)
    setRecActionError(null)
    Promise.all([
      listMatchingVerifiedProducts({
        crop: cropForMatching,
        disease: diseaseForMatching || undefined,
        limit: 6,
      }).catch(() => [] as ProductRecord[]),
      diagnosisId
        ? listRecommendations({ diagnosis_id: diagnosisId, limit: 20 }).catch(
            () => [] as ProductRecommendationRecord[],
          )
        : Promise.resolve([] as ProductRecommendationRecord[]),
    ])
      .then(([prods, recs]) => {
        if (!active) return
        setMatchingProducts(prods)
        setSavedRecs(recs)
      })
      .finally(() => {
        if (active) setProductsLoading(false)
      })
    return () => {
      active = false
    }
  }, [cropForMatching, diagnosisId, diseaseForMatching, isHealthyResult])

  const handleSaveRec = async (product: ProductRecord) => {
    if (!diagnosisId) return
    setRecActionError(null)
    try {
      const created = await createRecommendation({
        diagnosis_id: diagnosisId,
        product_id: product.id,
        recommendation_reason: `Verified catalog match for ${cropForMatching}${diseaseForMatching ? ` (${diseaseForMatching})` : ''}.`,
      })
      setSavedRecs((prev) => [created, ...prev.filter((r) => r.id !== created.id)])
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setRecActionError(apiErr?.message || 'Unable to save product recommendation.')
    }
  }

  const handleRemoveRec = async (recId: string) => {
    setRecActionError(null)
    try {
      await deleteRecommendation(recId)
      setSavedRecs((prev) => prev.filter((r) => r.id !== recId))
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setRecActionError(apiErr?.message || 'Unable to remove product recommendation.')
    }
  }

  const isZeroShotAdvisory =
    result.screening_mode === 'zero_shot_bioclip_rag' ||
    Boolean(result.advisory_mode) ||
    result.status === 'unsupported_crop' ||
    result.crop_support_tier === 'unsupported'
  const isExperimental = result.crop_support_tier === 'experimental'
  const isUnsupported = isZeroShotAdvisory
  const isUncertain =
    !isZeroShotAdvisory &&
    (result.status === 'uncertain_disease' ||
      result.status === 'plant_identification_uncertain' ||
      result.is_out_of_distribution)
  const isHealthy = result.status === 'healthy_detected' && !isUncertain
  const isDetected = result.status === 'detected' && !isUncertain

  const candidates = [
    ...(result.predicted_disease ? [result.predicted_disease] : []),
    ...result.alternative_diseases,
  ]

  const chartData = candidates.map((c) => ({
    name: c.disease_name,
    score: Number((c.confidence * 100).toFixed(1)),
    isHealthy: c.is_healthy,
  }))

  const handleFollowUpSubmit = async (questionText: string) => {
    const trimmed = questionText.trim()
    if (!trimmed || followUpLoading) return

    setFollowUpLoading(true)
    setFollowUpError(null)
    const cropCtx = result.identified_crop || 'crop'
    const condCtx = result.predicted_disease?.disease_name || result.status

    try {
      const response = await sendChatMessage({
        message: thecontextualMessageHelper(cropCtx, condCtx, ui.languageName, trimmed),
        language: effectiveLang,
      })
      setFollowUpHistory((prev) => [...prev, { question: trimmed, response }])
      setFollowUpInput('')
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setFollowUpError(apiErr?.message || 'Unable to get follow-up answer right now.')
    } finally {
      setFollowUpLoading(false)
    }
  }

  return (
    <Card className="space-y-5 animate-fade-up">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Microscope className="h-5 w-5 text-forest-700 dark:text-mint-300" />
            <h2 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
              Stage 2: Crop-Conditioned Disease Diagnosis
            </h2>
          </div>
          <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
            Crop verified: <span className="font-semibold">{result.identified_crop || 'Unknown'}</span>{' '}
            · Model: {result.model_info.architecture} ({result.model_info.model_version})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="slate" className="text-[10px]">
            <Globe2 className="h-3 w-3" />
            {ui.selectedLanguageLabel}: {ui.languageName}
          </Badge>
          {isExperimental && !isUnsupported && (
            <Badge variant="amber">
              <AlertTriangle className="h-3.5 w-3.5" />
              Experimental Tier — Verify with KVK
            </Badge>
          )}
          {isHealthy ? (
            <Badge variant="green">
              <ShieldCheck className="h-3.5 w-3.5" />
              Healthy Foliage
            </Badge>
          ) : isDetected ? (
            <Badge variant="red">
              <AlertOctagon className="h-3.5 w-3.5" />
              Disease Candidate Detected
            </Badge>
          ) : isZeroShotAdvisory ? (
            <Badge variant="blue">
              <Sparkles className="h-3.5 w-3.5" />
              AI Visual Screening Advisory
            </Badge>
          ) : (
            <Badge variant="amber">
              <AlertTriangle className="h-3.5 w-3.5" />
              Possible / Uncertain — Not Confirmed
            </Badge>
          )}
        </div>
      </div>

      {/* Experimental crop tier advisory */}
      {isExperimental && !isUnsupported && (
        <div className="space-y-1.5 rounded-xl border border-amber-200 bg-amber-50/85 p-4 text-xs text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
          <div className="flex items-center gap-2 font-semibold">
            <ShieldAlert className="h-4 w-4 text-amber-600 dark:text-amber-400" />
            <span>Experimental Coverage — Strict Uncertainty Gates Active</span>
          </div>
          <p className="leading-relaxed">
            <strong>{result.identified_crop}</strong> is in the <strong>experimental</strong> tier
            (stricter confidence/margin checks applied). Confirm any diagnosis with your local
            Krishi Vigyan Kendra (KVK) before applying any treatments.
          </p>
        </div>
      )}

      {/* Primary status + uploaded plant image card */}
      <div className="grid gap-4 sm:grid-cols-12">
        {previewUrl && (
          <div className="sm:col-span-4">
            <div className="overflow-hidden rounded-2xl border border-[#DCE7DD] bg-canvas dark:border-emerald-900 dark:bg-[#0c1510]">
              <img
                src={previewUrl}
                alt={result.identified_crop || 'Uploaded plant leaf'}
                className="h-40 w-full object-cover"
              />
              <p className="px-2.5 py-1.5 text-center text-[11px] font-medium text-charcoal-600 dark:text-emerald-200/75">
                {ui.uploadedPhotoLabel}: {result.image_metadata.filename}
              </p>
            </div>
          </div>
        )}

        <div className={previewUrl ? 'sm:col-span-8' : 'sm:col-span-12'}>
          {isZeroShotAdvisory ? (
            <div className="h-full space-y-3 rounded-2xl border border-emerald-200 bg-mint-50/65 p-4 text-sm text-charcoal-800 dark:border-emerald-900 dark:bg-[#0e1a13] dark:text-emerald-100">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-display font-bold text-charcoal-900 dark:text-white">
                  AI Visual Screening Advisory ({result.identified_crop})
                </p>
                {result.crop_identification_source === 'farmer_confirmed' && (
                  <Badge variant="amber" className="text-[10px]">
                    Farmer-Confirmed Crop (Not AI-Verified)
                  </Badge>
                )}
              </div>
              <p className="text-xs leading-relaxed text-charcoal-600 dark:text-emerald-200/80">
                Uses zero-shot BioCLIP visual symptom cues with preventive agricultural guidance
                (no trained EfficientNet-B0 class head exists for {result.identified_crop}; confirm
                with KVK before spraying).
              </p>

              {result.zero_shot_symptom_cues && result.zero_shot_symptom_cues.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-forest-800 dark:text-mint-300">
                    BioCLIP Zero-Shot Visual Symptom Cues
                  </p>
                  <div className="space-y-1.5">
                    {result.zero_shot_symptom_cues.map((cue) => (
                      <div
                        key={cue.key}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#DCE7DD] bg-white px-3 py-2 text-xs dark:border-emerald-950 dark:bg-[#111c16]"
                      >
                        <span className="font-medium text-charcoal-900 dark:text-white">
                          {cue.label}
                        </span>
                        <span className="text-[11px] font-semibold text-forest-700 dark:text-mint-300">
                          Similarity {formatScore(cue.similarity, 3)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {result.observed_symptoms_input && (
                <p className="rounded-xl bg-white/80 px-3 py-2 text-xs text-charcoal-700 dark:bg-[#111c16] dark:text-emerald-200/85">
                  <strong>Farmer-reported symptoms:</strong> {result.observed_symptoms_input}
                </p>
              )}
            </div>
          ) : result.predicted_disease ? (
            <div
              className={`h-full rounded-2xl border p-4 sm:p-5 ${
                isHealthy
                  ? 'border-emerald-200 bg-mint-50/75 dark:border-emerald-800/70 dark:bg-emerald-950/35'
                  : isDetected
                    ? 'border-red-200 bg-red-50/70 dark:border-red-800/70 dark:bg-red-950/30'
                    : 'border-amber-200 bg-amber-50/75 dark:border-amber-800/70 dark:bg-amber-950/35'
              }`}
            >
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="text-xs font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/70">
                      {isUncertain
                        ? 'Possible Condition (Uncertain — Not Confirmed)'
                        : isHealthy
                          ? 'Healthy Visual Screen'
                          : 'Predicted Disease Candidate (Visual Screen)'}
                    </p>
                    {result.crop_identification_source === 'farmer_confirmed' && (
                      <Badge variant="amber" className="text-[10px]">
                        Farmer-Confirmed Crop (Not AI-Verified)
                      </Badge>
                    )}
                  </div>
                  <h3 className="mt-1 font-display text-2xl font-extrabold text-charcoal-900 dark:text-white">
                    {result.predicted_disease.disease_name}
                  </h3>
                  <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                    Crop: {result.predicted_disease.crop} · Category:{' '}
                    {result.predicted_disease.category_type} · Support tier:{' '}
                    <span className="capitalize font-semibold">{result.crop_support_tier}</span>
                  </p>
                </div>

                <div className="text-left sm:text-right">
                  <p className="text-xs font-medium text-charcoal-500 dark:text-emerald-200/70">
                    Calibrated Confidence
                  </p>
                  <p
                    className={`font-display text-2xl font-extrabold ${
                      isHealthy
                        ? 'text-forest-800 dark:text-mint-300'
                        : isDetected
                          ? 'text-red-700 dark:text-red-300'
                          : 'text-amber-700 dark:text-amber-300'
                    }`}
                  >
                    {formatPercent(result.predicted_disease.confidence)}
                  </p>
                  {result.probability_margin !== undefined && result.probability_margin !== null && (
                    <p className="text-xs text-charcoal-500 dark:text-emerald-200/65">
                      Margin vs runner-up: {formatPercent(result.probability_margin)}
                    </p>
                  )}
                </div>
              </div>

              <p className="mt-3 text-sm leading-relaxed text-charcoal-700 dark:text-emerald-100/85">
                {result.message}
              </p>
            </div>
          ) : (
            <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 text-sm text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/35 dark:text-amber-100">
              <p>{result.message}</p>
            </div>
          )}
        </div>
      </div>

      {/* Uncertainty / OOD warnings + retry (suppressed on clean zero-shot advisory mode) */}
      {!isZeroShotAdvisory &&
        (result.is_out_of_distribution || result.uncertainty_reasons.length > 0 || result.low_confidence_guidance) && (
        <div className="space-y-2 rounded-xl border border-amber-200 bg-amber-50/85 p-4 text-xs text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-semibold">
              <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400" />
              <span>
                {result.is_out_of_distribution
                  ? 'Out-of-distribution image warning — Not confirmed'
                  : 'Confidence & field verification required'}
              </span>
            </div>
            {onRetryDetection && (
              <Button variant="outline" size="sm" leftIcon={<RefreshCw className="h-3.5 w-3.5" />} onClick={onRetryDetection}>
                Retry Check
              </Button>
            )}
          </div>
          {result.low_confidence_guidance && (
            <p className="leading-relaxed">{result.low_confidence_guidance}</p>
          )}
          {result.uncertainty_reasons.length > 0 && (
            <ul className="list-disc space-y-1 pl-5">
              {result.uncertainty_reasons.map((r, i) => (
                <li key={i}>{ui.reasonDescriptions[r] || r.replace(/_/g, ' ')}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Candidate probabilities chart */}
      {chartData.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/65">
            Within-Crop Class Probabilities (Alternative Predictions Included)
          </h4>
          <div className="h-48 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ left: 10, right: 20, top: 4, bottom: 4 }}>
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fontSize: 11, fill: '#6E8076' }}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={130}
                  tick={{ fontSize: 11, fill: '#36473E' }}
                />
                <Tooltip
                  formatter={(value: number) => [`${value.toFixed(1)}%`, 'Probability']}
                  contentStyle={{
                    borderRadius: '12px',
                    border: '1px solid #DCE7DD',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="score" radius={[0, 8, 8, 0]} barSize={20}>
                  {chartData.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={
                        entry.isHealthy
                          ? '#2E7D32'
                          : idx === 0
                            ? isUncertain
                              ? '#D97706'
                              : '#B91C1C'
                            : '#94A3B8'
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Simplified 4-field diagnosis summary (Plant, Disease/Healthy, Confidence, Suggestion) */}
      {(() => {
        const lbl = SUMMARY_LABELS[effectiveLang] ?? SUMMARY_LABELS.en
        const plantDisplay =
          result.identified_crop ||
          result.plant_identification?.predicted_plant?.plant_name ||
          '—'
        const isDetected = result.status === 'detected' && result.predicted_disease
        const isHealthy = result.status === 'healthy_detected' || Boolean(result.predicted_disease?.is_healthy)
        const diseaseDisplay = isHealthy
          ? lbl.healthy
          : isDetected
            ? result.predicted_disease?.disease_name || lbl.inconclusive
            : result.status === 'unsupported_crop'
              ? lbl.unsupported
              : result.status === 'plant_identification_uncertain'
                ? lbl.unclear
                : lbl.inconclusive
        const rawConf =
          (isDetected || isHealthy) && result.predicted_disease
            ? result.predicted_disease.confidence
            : null
        const confDisplay = rawConf !== null ? `${Math.round(rawConf * 100)}%` : '—'
        const quickRecDisplay =
          result.quick_recommendation?.trim() ||
          getFallbackQuickRecommendation(result, effectiveLang)
        const suggestionDisplay =
          result.concise_suggestion ||
          result.agricultural_guidance?.summary ||
          result.low_confidence_guidance ||
          result.message
        const speakLine = `${lbl.plant}: ${plantDisplay}. ${lbl.disease}: ${diseaseDisplay}.${
          rawConf !== null ? ` ${lbl.confidence}: ${confDisplay}.` : ''
        } ${lbl.quickRecommendation}: ${quickRecDisplay} ${lbl.suggestion}: ${suggestionDisplay}`

        return (
          <div className="space-y-4 rounded-2xl border border-mint-200 bg-mint-50/60 p-4 sm:p-5 dark:border-emerald-900 dark:bg-[#0e1a13]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Leaf className="h-4 w-4 text-forest-800 dark:text-mint-300" />
                <h4 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
                  {lbl.heading}
                </h4>
              </div>
              {tts.isSupported && (
                !tts.isSpeaking ? (
                  <Button
                    variant="outline"
                    size="sm"
                    leftIcon={<Volume2 className="h-3.5 w-3.5" />}
                    onClick={() => tts.speak(speakLine, effectiveLang)}
                  >
                    {lbl.listen}
                  </Button>
                ) : (
                  <Button
                    variant="ghost"
                    size="sm"
                    leftIcon={<Square className="h-3 w-3" />}
                    onClick={() => tts.stop()}
                  >
                    {lbl.stop}
                  </Button>
                )
              )}
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-xl border border-[#DCE7DD] bg-white p-3.5 dark:border-emerald-950 dark:bg-[#111c16]">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-charcoal-500 dark:text-emerald-200/70">
                  {lbl.plant}
                </p>
                <p className="mt-1 font-display text-base font-bold text-charcoal-900 dark:text-white">
                  {plantDisplay}
                </p>
              </div>
              <div className="rounded-xl border border-[#DCE7DD] bg-white p-3.5 dark:border-emerald-950 dark:bg-[#111c16]">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-charcoal-500 dark:text-emerald-200/70">
                  {lbl.disease}
                </p>
                <p
                  className={`mt-1 font-display text-base font-bold ${
                    isHealthy
                      ? 'text-emerald-700 dark:text-emerald-300'
                      : isDetected
                        ? 'text-amber-800 dark:text-amber-300'
                        : 'text-charcoal-800 dark:text-white'
                  }`}
                >
                  {diseaseDisplay}
                </p>
              </div>
              <div className="rounded-xl border border-[#DCE7DD] bg-white p-3.5 dark:border-emerald-950 dark:bg-[#111c16]">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-charcoal-500 dark:text-emerald-200/70">
                  {lbl.confidence}
                </p>
                <p className="mt-1 font-display text-base font-bold text-charcoal-900 dark:text-white">
                  {confDisplay}
                </p>
              </div>
            </div>

            <div className="space-y-3 rounded-xl border border-emerald-200/80 bg-white p-3.5 dark:border-emerald-900 dark:bg-[#111c16]">
              <div className="rounded-lg border border-forest-700/20 bg-mint-50 px-3 py-2.5 dark:border-emerald-800/70 dark:bg-emerald-950/35">
                <p className="text-[11px] font-bold uppercase tracking-wide text-forest-800 dark:text-mint-300">
                  {lbl.quickRecommendation}
                </p>
                <p className="mt-0.5 text-sm font-semibold leading-snug text-charcoal-900 dark:text-white">
                  {quickRecDisplay}
                </p>
              </div>
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wide text-charcoal-500 dark:text-emerald-200/70">
                  {lbl.suggestion}
                </p>
                <p className="mt-1 text-sm leading-relaxed text-charcoal-800 dark:text-emerald-50/90">
                  {suggestionDisplay}
                </p>
              </div>
            </div>
          </div>
        )
      })()}

      {/* Ask Follow-Up Question directly from Diagnosis Result */}
      <div className="space-y-3 rounded-2xl border border-[#DCE7DD] bg-white p-4 sm:p-5 dark:border-emerald-900 dark:bg-[#0f1913]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <MessageSquarePlus className="h-4 w-4 text-forest-800 dark:text-mint-300" />
            <h4 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
              {ui.followUpHeading}
            </h4>
          </div>
          <Link
            to="/chat"
            className="text-xs font-semibold text-forest-700 hover:underline dark:text-mint-300"
          >
            Open Full Chatbot →
          </Link>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {ui.followUpPrompts.map((promptText, idx) => (
            <button
              key={idx}
              type="button"
              disabled={followUpLoading}
              onClick={() => void handleFollowUpSubmit(promptText)}
              className="rounded-full border border-[#DCE7DD] bg-canvas px-3 py-1 text-[11px] font-medium text-charcoal-700 transition hover:border-leaf-500 hover:bg-mint-50 dark:border-emerald-900 dark:bg-[#121f17] dark:text-emerald-100/85"
            >
              {promptText}
            </button>
          ))}
        </div>

        <form
          onSubmit={(e: FormEvent) => {
            e.preventDefault()
            void handleFollowUpSubmit(followUpInput)
          }}
          className="flex flex-col gap-2 sm:flex-row"
        >
          <input
            type="text"
            value={followUpInput}
            onChange={(e) => setFollowUpInput(e.target.value)}
            placeholder={ui.followUpPlaceholder}
            disabled={followUpLoading}
            className="flex-1 rounded-xl border border-[#DCE7DD] bg-canvas px-3.5 py-2 text-xs text-charcoal-900 outline-none focus:border-forest-700 dark:border-emerald-900 dark:bg-[#0b130f] dark:text-white"
          />
          <Button
            type="submit"
            size="sm"
            loading={followUpLoading}
            disabled={!followUpInput.trim() || followUpLoading}
            leftIcon={followUpLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
          >
            {ui.followUpSend}
          </Button>
        </form>
        <p className="text-[11px] text-charcoal-500 dark:text-emerald-200/60">{ui.followUpHint}</p>

        {followUpError && (
          <p className="text-xs font-medium text-red-700 dark:text-red-300">{followUpError}</p>
        )}

        {followUpHistory.length > 0 && (
          <div className="space-y-3 pt-2">
            {followUpHistory.map((item, idx) => (
              <div
                key={idx}
                className="space-y-2 rounded-xl border border-[#E3ECE4] bg-canvas p-3.5 text-xs dark:border-emerald-950 dark:bg-[#0c1510]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="font-semibold text-charcoal-900 dark:text-white">
                    Q: {item.question}
                  </p>
                  {tts.isSupported && (
                    <Button
                      variant="ghost"
                      size="sm"
                      leftIcon={<Volume2 className="h-3 w-3" />}
                      onClick={() => tts.speak(item.response.reply, effectiveLang)}
                    >
                      {ui.listenLabel}
                    </Button>
                  )}
                </div>
                <p className="whitespace-pre-wrap leading-relaxed text-charcoal-700 dark:text-emerald-100/85">
                  {item.response.reply}
                </p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Verified Product Recommendations (never invents efficacy/dosage/safety) */}
      {!isHealthyResult && cropForMatching && (
        <div className="space-y-3 rounded-2xl border border-[#DCE7DD] bg-canvas p-4 dark:border-emerald-950 dark:bg-[#0e1913]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-forest-700 dark:text-mint-300" />
              <h3 className="text-sm font-bold text-charcoal-900 dark:text-white">
                Verified Matching Products
              </h3>
            </div>
            <Link
              to="/products"
              className="text-xs font-semibold text-forest-800 hover:underline dark:text-mint-300"
            >
              Browse Catalog
            </Link>
          </div>

          {(isUncertain || isExperimental || isUnsupported || result.is_out_of_distribution) && (
            <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-100">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700 dark:text-amber-300" />
              <span>
                Expert consultation required: confirm the diagnosis with your local KVK or
                agricultural officer before applying any product.
              </span>
            </div>
          )}

          {recActionError && (
            <p className="text-xs text-red-600 dark:text-red-400">{recActionError}</p>
          )}

          {productsLoading ? (
            <p className="text-xs text-charcoal-500">Checking verified product catalog…</p>
          ) : matchingProducts.length === 0 ? (
            <p className="text-xs text-charcoal-600 dark:text-emerald-200/75">
              No verified products match {cropForMatching}
              {diseaseForMatching ? ` / ${diseaseForMatching}` : ''} in the catalog yet. Follow
              non-chemical IPM measures and consult your local KVK officer.
            </p>
          ) : (
            <div className="grid gap-2.5 sm:grid-cols-2">
              {matchingProducts.map((product) => {
                const existingRec = savedRecs.find((r) => r.product_id === product.id)
                return (
                  <div
                    key={product.id}
                    className="space-y-2 rounded-xl border border-[#DCE7DD] bg-white p-3 text-xs dark:border-emerald-950 dark:bg-[#111c16]"
                  >
                    <div className="flex items-start gap-2.5">
                      <MiniProductThumb
                        imageUrl={product.image_url}
                        productName={product.product_name}
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <p className="font-bold text-charcoal-900 dark:text-white">
                              {product.product_name}
                            </p>
                            {(product.brand || product.manufacturer) && (
                              <p className="text-[11px] text-charcoal-500">
                                {[product.brand, product.manufacturer].filter(Boolean).join(' · ')}
                              </p>
                            )}
                          </div>
                          <Badge variant="green" className="shrink-0 text-[10px]">
                            Verified
                          </Badge>
                        </div>
                      </div>
                    </div>
                    {product.active_ingredient && (
                      <p className="text-charcoal-600 dark:text-emerald-200/80">
                        Active ingredient: {product.active_ingredient}
                      </p>
                    )}
                    <p className="text-[11px] text-amber-800 dark:text-amber-200">
                      Safety:{' '}
                      {product.safety_precautions ||
                        'Follow the printed product label and consult your local KVK officer.'}
                    </p>
                    {diagnosisId && (
                      <div className="pt-1">
                        {existingRec ? (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => void handleRemoveRec(existingRec.id)}
                          >
                            Remove Saved
                          </Button>
                        ) : (
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => void handleSaveRec(product)}
                          >
                            Save to Diagnosis
                          </Button>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* OOD / Calibration telemetry strip */}
      {(result.ood_similarity !== undefined && result.ood_similarity !== null) ||
      (result.logit_energy !== undefined && result.logit_energy !== null) ||
      result.model_info.ood_method ? (
        <div className="flex flex-wrap gap-x-4 gap-y-1.5 rounded-xl border border-[#E3ECE4] bg-canvas px-3.5 py-2.5 text-[11px] text-charcoal-600 dark:border-emerald-950 dark:bg-[#0e1712] dark:text-emerald-200/70">
          {result.crop_support_tier && (
            <span>
              Tier:{' '}
              <strong className="capitalize text-charcoal-900 dark:text-white">
                {result.crop_support_tier}
              </strong>
            </span>
          )}
          {result.ood_similarity !== undefined && result.ood_similarity !== null && (
            <span>
              OOD Cosine: <strong>{formatScore(result.ood_similarity)}</strong>
              {result.ood_threshold !== undefined && result.ood_threshold !== null
                ? ` (floor ${formatScore(result.ood_threshold, 2)})`
                : ''}
            </span>
          )}
          {result.logit_energy !== undefined && result.logit_energy !== null && (
            <span>
              Logit Energy: <strong>{formatScore(result.logit_energy, 2)}</strong>
              {result.ood_energy_threshold !== undefined && result.ood_energy_threshold !== null
                ? ` (floor ${formatScore(result.ood_energy_threshold, 2)})`
                : ''}
            </span>
          )}
          {result.calibration_temperature !== undefined &&
            result.calibration_temperature !== null && (
              <span>
                Temp T: <strong>{formatScore(result.calibration_temperature, 2)}</strong>
              </span>
            )}
          {result.model_info.ood_method && (
            <span className="text-charcoal-500 dark:text-emerald-200/55">
              OOD: {result.model_info.ood_method}
            </span>
          )}
        </div>
      ) : null}

      {result.confidence_calibration_note && (
        <p className="text-[11px] leading-relaxed text-charcoal-500 dark:text-emerald-200/60">
          {result.confidence_calibration_note}
        </p>
      )}
    </Card>
  )
}

function MiniProductThumb({
  imageUrl,
  productName,
}: {
  imageUrl?: string | null
  productName: string
}) {
  const [failed, setFailed] = useState(false)
  let safeUrl: string | null = null
  if (!failed && imageUrl) {
    try {
      const parsed = new URL(imageUrl.trim())
      if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
        safeUrl = parsed.toString()
      }
    } catch {
      safeUrl = null
    }
  }
  return (
    <div className="flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-[#DCE7DD] bg-white p-1 dark:border-emerald-900 dark:bg-[#0f1a14]">
      {safeUrl ? (
        <img
          src={safeUrl}
          alt={productName}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setFailed(true)}
          className="h-full w-full object-contain"
        />
      ) : (
        <PackageCheck className="h-4 w-4 text-leaf-500/70 dark:text-mint-300/60" />
      )}
    </div>
  )
}

function thecontextualMessageHelper(
  cropCtx: string,
  condCtx: string,
  langName: string,
  trimmed: string,
): string {
  return `[Crop: ${cropCtx} | Visual status: ${condCtx} | Respond strictly in ${langName}] ${trimmed}`
}
