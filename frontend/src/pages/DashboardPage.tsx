import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  CloudRain,
  Droplets,
  Eye,
  Loader2,
  MapPin,
  MessageSquareText,
  RefreshCw,
  ScanSearch,
  Sprout,
  Sun,
  Thermometer,
  Trash2,
  Wind,
  X,
} from 'lucide-react'
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { DiseaseResultPanel } from '../components/DiagnosisResultPanel'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import {
  deleteWeatherHistory,
  fetchCurrentWeather,
  fetchProtectedHistoryImageBlobUrl,
  getDiagnosisHistoryDetail,
  listWeatherHistory,
  type HistoryDetailRecord,
  type WeatherHistoryRecord,
} from '../services'
import type { WeatherSnapshot } from '../types/api'
import { formatDateTime, formatPercent, formatRelativeTime } from '../utils/formatters'
import { UI_TEXT } from '../utils/uiI18n'

function ProtectedHistoryThumbnail({ recordId, alt }: { recordId: string; alt: string }) {
  const [src, setSrc] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    let createdUrl: string | null = null
    void fetchProtectedHistoryImageBlobUrl(recordId).then((url) => {
      if (!active) {
        if (url) URL.revokeObjectURL(url)
        return
      }
      createdUrl = url
      setSrc(url)
    })
    return () => {
      active = false
      if (createdUrl) URL.revokeObjectURL(createdUrl)
    }
  }, [recordId])

  if (!src) {
    return (
      <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-mint-100 text-forest-700 dark:bg-forest-900/60 dark:text-mint-300">
        <Sprout className="h-5 w-5" />
      </div>
    )
  }

  return (
    <img
      src={src}
      alt={alt}
      className="h-12 w-12 shrink-0 rounded-xl border border-[#DCE7DD] object-cover dark:border-emerald-900"
    />
  )
}

export function DashboardPage() {
  const {
    user,
    farms,
    activeFarm,
    diagnosisHistory,
    deleteDiagnosisRecord,
    settings,
  } = useApp()
  const { showToast } = useToast()
  const t = UI_TEXT[settings.language] ?? UI_TEXT.en

  const weatherLocation = activeFarm?.location || user?.farmLocation || ''
  const [weather, setWeather] = useState<WeatherSnapshot | null>(null)
  const [weatherLoading, setWeatherLoading] = useState(false)
  const [weatherHistory, setWeatherHistory] = useState<WeatherHistoryRecord[]>([])

  const [selectedDetail, setSelectedDetail] = useState<HistoryDetailRecord | null>(null)
  const [selectedImageUrl, setSelectedImageUrl] = useState<string | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)

  const loadWeatherHistory = useCallback(async () => {
    if (!activeFarm?.id) {
      setWeatherHistory([])
      return
    }
    try {
      const items = await listWeatherHistory({ farm_id: activeFarm.id, limit: 6 })
      setWeatherHistory(items)
    } catch {
      // non-blocking
    }
  }, [activeFarm?.id])

  const loadWeather = useCallback(async () => {
    if (!weatherLocation.trim()) {
      setWeather(null)
      return
    }
    setWeatherLoading(true)
    try {
      const data = await fetchCurrentWeather({
        location_name: weatherLocation.trim(),
        farm_id: activeFarm?.id,
        save_history: Boolean(activeFarm?.id),
      })
      setWeather(data)
      if (data.available && activeFarm?.id) {
        void loadWeatherHistory()
      }
    } catch {
      setWeather({
        available: false,
        status: 'unavailable',
        location_name: weatherLocation,
        message: 'Weather information unavailable',
      })
    } finally {
      setWeatherLoading(false)
    }
  }, [activeFarm?.id, loadWeatherHistory, weatherLocation])

  useEffect(() => {
    void loadWeather()
  }, [loadWeather])

  useEffect(() => {
    void loadWeatherHistory()
  }, [loadWeatherHistory])

  useEffect(() => {
    return () => {
      if (selectedImageUrl) URL.revokeObjectURL(selectedImageUrl)
    }
  }, [selectedImageUrl])

  const openHistoryReport = async (recordId: string, hasImage?: boolean) => {
    setDetailLoading(true)
    if (selectedImageUrl) {
      URL.revokeObjectURL(selectedImageUrl)
      setSelectedImageUrl(null)
    }
    try {
      const [detail, imgUrl] = await Promise.all([
        getDiagnosisHistoryDetail(recordId),
        hasImage ? fetchProtectedHistoryImageBlobUrl(recordId) : Promise.resolve(null),
      ])
      setSelectedDetail(detail)
      setSelectedImageUrl(imgUrl)
    } catch {
      showToast(t.errors.generic, 'error')
    } finally {
      setDetailLoading(false)
    }
  }

  const closeHistoryModal = () => {
    setSelectedDetail(null)
    if (selectedImageUrl) {
      URL.revokeObjectURL(selectedImageUrl)
      setSelectedImageUrl(null)
    }
  }

  const totalAcres = farms.reduce((sum, f) => sum + (Number(f.sizeAcres) || 0), 0)
  const healthyCount = diagnosisHistory.filter((d) => d.isHealthy === true).length
  const issueCount = diagnosisHistory.filter((d) => d.diseaseStatus === 'detected').length

  const cropChartData = (() => {
    const map = new Map<string, number>()
    for (const farm of farms) {
      const perCrop = farm.crops.length > 0 ? farm.sizeAcres / farm.crops.length : 0
      for (const crop of farm.crops) {
        map.set(crop, (map.get(crop) ?? 0) + perCrop)
      }
    }
    return Array.from(map.entries()).map(([crop, acres]) => ({
      crop,
      acres: Number(acres.toFixed(1)),
    }))
  })()

  return (
    <div className="space-y-6 animate-fade-up">
      {/* Welcome Banner */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-forest-900 via-forest-800 to-leaf-600 p-6 text-white shadow-lg shadow-forest-950/15 sm:p-8">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-center">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full bg-white/15 px-3 py-1 text-xs font-semibold text-mint-100">
              <Sun className="h-3.5 w-3.5" />
              Welcome back, {user?.name ?? 'Farmer'}
              {weatherLocation ? ` · ${weatherLocation}` : ''}
            </div>
            <h2 className="font-display text-2xl font-extrabold tracking-tight sm:text-3xl">
              Your Smart Farm Command Center
            </h2>
            <p className="max-w-xl text-sm text-mint-100/90">
              Run plant species checks, view calibrated disease screenings with NIPHM guidance, monitor
              local farm weather, and revisit past crop reports anytime.
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <Link to="/diagnose">
              <Button
                variant="secondary"
                size="lg"
                className="bg-white text-forest-900 hover:bg-mint-50"
                leftIcon={<ScanSearch className="h-4 w-4" />}
              >
                {t.nav.diagnose}
              </Button>
            </Link>
            <Link to="/chat">
              <Button
                variant="ghost"
                size="lg"
                className="border border-white/30 text-white hover:bg-white/10 hover:text-white"
                leftIcon={<MessageSquareText className="h-4 w-4" />}
              >
                {t.nav.chat}
              </Button>
            </Link>
          </div>
        </div>
      </div>

      {/* Quick Action Cards & Crop Health Overview */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Link to="/diagnose">
          <Card hoverable className="h-full space-y-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
              <ScanSearch className="h-5 w-5" />
            </div>
            <div>
              <h3 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
                {t.nav.diagnose}
              </h3>
              <p className="mt-1 text-xs text-charcoal-500 dark:text-emerald-200/70">
                BioCLIP verification + multi-crop disease screen
              </p>
            </div>
          </Card>
        </Link>

        <Link to="/chat">
          <Card hoverable className="h-full space-y-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
              <MessageSquareText className="h-5 w-5" />
            </div>
            <div>
              <h3 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
                {t.nav.chat}
              </h3>
              <p className="mt-1 text-xs text-charcoal-500 dark:text-emerald-200/70">
                Ask farming questions in EN / हिन्दी / తెలుగు
              </p>
            </div>
          </Card>
        </Link>

        <Link to="/knowledge">
          <Card hoverable className="h-full space-y-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
              <BookOpen className="h-5 w-5" />
            </div>
            <div>
              <h3 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
                {t.nav.knowledge}
              </h3>
              <p className="mt-1 text-xs text-charcoal-500 dark:text-emerald-200/70">
                82 official NIPHM crop IPM manuals
              </p>
            </div>
          </Card>
        </Link>

        <Card className="h-full space-y-2">
          <div className="flex items-center justify-between">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
              <Activity className="h-5 w-5" />
            </div>
            <Badge variant={issueCount > 0 ? 'amber' : 'green'}>
              {diagnosisHistory.length} Scans
            </Badge>
          </div>
          <div>
            <h3 className="font-display text-sm font-bold text-charcoal-900 dark:text-white">
              {t.dashboard.cropHealthOverview}
            </h3>
            <p className="mt-1 text-xs text-charcoal-500 dark:text-emerald-200/70">
              {healthyCount} healthy · {issueCount} issue alerts · {farms.length}{' '}
              {farms.length === 1 ? 'farm' : 'farms'} ({totalAcres.toFixed(1)} ac)
            </p>
          </div>
        </Card>
      </div>

      {/* Live Farm Weather + Short-Term Outlook */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CloudRain className="h-5 w-5 text-sky-600 dark:text-sky-400" />
            <div>
              <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                {t.dashboard.weatherTitle}
              </h3>
              <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                {weatherLocation || 'Set your location in Farm Profile to enable local weather'}
              </p>
            </div>
          </div>
          {weatherLocation && (
            <Button
              variant="ghost"
              size="sm"
              leftIcon={<RefreshCw className={`h-3.5 w-3.5 ${weatherLoading ? 'animate-spin' : ''}`} />}
              onClick={() => void loadWeather()}
            >
              Refresh
            </Button>
          )}
        </div>

        {weatherLoading && !weather ? (
          <div className="flex items-center gap-2 text-xs text-charcoal-500">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Loading live Open-Meteo weather…</span>
          </div>
        ) : weather?.available ? (
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-4">
              <div className="rounded-xl bg-sky-50/70 p-3 dark:bg-sky-950/25">
                <div className="flex items-center gap-1.5 text-xs text-charcoal-500 dark:text-emerald-200/70">
                  <Thermometer className="h-3.5 w-3.5 text-amber-600" />
                  Temperature
                </div>
                <p className="mt-1 font-display text-lg font-extrabold text-charcoal-900 dark:text-white">
                  {weather.temperature_c !== null && weather.temperature_c !== undefined
                    ? `${weather.temperature_c.toFixed(1)}°C`
                    : '—'}
                </p>
                <p className="text-[11px] text-charcoal-500">{weather.weather_condition || 'Current'}</p>
              </div>

              <div className="rounded-xl bg-sky-50/70 p-3 dark:bg-sky-950/25">
                <div className="flex items-center gap-1.5 text-xs text-charcoal-500 dark:text-emerald-200/70">
                  <Droplets className="h-3.5 w-3.5 text-sky-600" />
                  Humidity
                </div>
                <p className="mt-1 font-display text-lg font-extrabold text-charcoal-900 dark:text-white">
                  {weather.relative_humidity_pct !== null &&
                  weather.relative_humidity_pct !== undefined
                    ? `${weather.relative_humidity_pct.toFixed(0)}%`
                    : '—'}
                </p>
                <p className="text-[11px] text-charcoal-500">Relative humidity</p>
              </div>

              <div className="rounded-xl bg-sky-50/70 p-3 dark:bg-sky-950/25">
                <div className="flex items-center gap-1.5 text-xs text-charcoal-500 dark:text-emerald-200/70">
                  <CloudRain className="h-3.5 w-3.5 text-sky-700" />
                  Rainfall
                </div>
                <p className="mt-1 font-display text-lg font-extrabold text-charcoal-900 dark:text-white">
                  {weather.rain_mm !== null && weather.rain_mm !== undefined
                    ? `${weather.rain_mm.toFixed(1)} mm`
                    : `${(weather.precipitation_mm ?? 0).toFixed(1)} mm`}
                </p>
                <p className="text-[11px] text-charcoal-500">Observed precipitation</p>
              </div>

              <div className="rounded-xl bg-sky-50/70 p-3 dark:bg-sky-950/25">
                <div className="flex items-center gap-1.5 text-xs text-charcoal-500 dark:text-emerald-200/70">
                  <Wind className="h-3.5 w-3.5 text-slate-600" />
                  Wind
                </div>
                <p className="mt-1 font-display text-lg font-extrabold text-charcoal-900 dark:text-white">
                  {weather.wind_speed_kmh !== null && weather.wind_speed_kmh !== undefined
                    ? `${weather.wind_speed_kmh.toFixed(1)} km/h`
                    : '—'}
                </p>
                <p className="text-[11px] text-charcoal-500">{weather.source_provider || 'Open-Meteo'}</p>
              </div>
            </div>

            {weather.forecast_days && weather.forecast_days.length > 0 && (
              <div className="space-y-2">
                <p className="text-xs font-semibold text-charcoal-700 dark:text-emerald-200/80">
                  {t.dashboard.forecastLabel}: {weather.forecast_summary}
                </p>
                <div className="grid gap-2 sm:grid-cols-3">
                  {weather.forecast_days.slice(0, 3).map((d) => (
                    <div
                      key={d.date}
                      className="flex items-center justify-between rounded-xl border border-[#DCE7DD] bg-white px-3 py-2 text-xs dark:border-emerald-950 dark:bg-[#111c16]"
                    >
                      <div>
                        <p className="font-semibold text-charcoal-900 dark:text-white">{d.date}</p>
                        <p className="text-[11px] text-charcoal-500">{d.weather_condition || 'Forecast'}</p>
                      </div>
                      <div className="text-right">
                        <p className="font-semibold text-charcoal-800 dark:text-emerald-100">
                          {d.temp_min_c != null && d.temp_max_c != null
                            ? `${d.temp_min_c.toFixed(0)}–${d.temp_max_c.toFixed(0)}°C`
                            : '—'}
                        </p>
                        <p className="text-[11px] text-sky-700 dark:text-sky-300">
                          {d.precipitation_probability_pct !== null &&
                          d.precipitation_probability_pct !== undefined
                            ? `${d.precipitation_probability_pct.toFixed(0)}% rain`
                            : ''}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#DCE7DD] bg-mint-50/40 px-4 py-3 text-xs text-charcoal-600 dark:border-emerald-950 dark:bg-[#0e1913] dark:text-emerald-200/75">
            <span>{t.dashboard.weatherUnavailable}</span>
            <Link to="/farms">
              <Button size="sm" variant="outline">
                Update Farm Location
              </Button>
            </Link>
          </div>
        )}

        {weatherHistory.length > 0 && (
          <div className="space-y-2 border-t border-[#E6EFE7] pt-3 dark:border-emerald-950">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/65">
              Recent Saved Weather History ({weatherHistory.length})
            </p>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {weatherHistory.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-2 rounded-xl border border-[#DCE7DD] bg-white px-3 py-2 text-[11px] dark:border-emerald-950 dark:bg-[#111c16]"
                >
                  <div className="min-w-0">
                    <p className="truncate font-semibold text-charcoal-900 dark:text-white">
                      {item.temperature != null ? `${item.temperature.toFixed(1)}°C` : '—'} ·{' '}
                      {item.humidity != null ? `${item.humidity.toFixed(0)}% RH` : '—'}
                    </p>
                    <p className="truncate text-charcoal-500 dark:text-emerald-200/65">
                      {item.weather_condition || item.source || 'Recorded'} ·{' '}
                      {formatRelativeTime(item.recorded_at)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      void deleteWeatherHistory(item.id)
                        .then(() => {
                          setWeatherHistory((prev) => prev.filter((w) => w.id !== item.id))
                        })
                        .catch(() => showToast(t.errors.generic, 'error'))
                    }}
                    className="rounded p-1 text-charcoal-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40"
                    aria-label="Delete weather history entry"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </Card>

      {/* Main Grid: Saved History + Active Farm */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="space-y-4 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                {t.dashboard.historyTitle}
              </h3>
              <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                {t.dashboard.historySubtitle}
              </p>
            </div>
            <Link to="/diagnose">
              <Button size="sm" rightIcon={<ArrowRight className="h-3.5 w-3.5" />}>
                New Scan
              </Button>
            </Link>
          </div>

          {diagnosisHistory.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-[#C7D8C9] bg-mint-50/40 px-4 py-10 text-center dark:border-emerald-900 dark:bg-[#0e1913]">
              <Sprout className="mb-3 h-10 w-10 text-leaf-500/70 dark:text-mint-300/60" />
              <p className="text-sm font-semibold text-charcoal-900 dark:text-white">
                No plant scans saved yet
              </p>
              <p className="mt-1 max-w-sm text-xs text-charcoal-500 dark:text-emerald-200/70">
                {t.dashboard.emptyHistory}
              </p>
              <Link to="/diagnose" className="mt-4">
                <Button size="sm" rightIcon={<ArrowRight className="h-4 w-4" />}>
                  Start First Analysis
                </Button>
              </Link>
            </div>
          ) : (
            <div className="divide-y divide-[#E7EFE8] dark:divide-emerald-950">
              {diagnosisHistory.slice(0, 8).map((item) => (
                <div
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-3 py-3"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    {item.hasImage ? (
                      <ProtectedHistoryThumbnail
                        recordId={item.id}
                        alt={item.plantName || item.filename}
                      />
                    ) : (
                      <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-mint-100 text-forest-700 dark:bg-forest-900/60 dark:text-mint-300">
                        <Sprout className="h-5 w-5" />
                      </div>
                    )}

                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-semibold text-charcoal-900 dark:text-white">
                          {item.plantName || 'Unidentified plant'}
                        </span>
                        {item.cropIdentificationSource === 'farmer_confirmed' && (
                          <Badge variant="amber" className="text-[10px]">
                            Farmer-Confirmed
                          </Badge>
                        )}
                        {item.diseaseName ? (
                          <Badge variant={item.isHealthy ? 'green' : 'amber'}>
                            {item.diseaseName}
                          </Badge>
                        ) : (
                          <Badge variant="slate">{item.plantStatus.replace(/_/g, ' ')}</Badge>
                        )}
                      </div>
                      <p className="mt-0.5 truncate text-xs text-charcoal-500 dark:text-emerald-200/65">
                        {item.filename} · {formatRelativeTime(item.timestamp)}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-forest-800 dark:text-mint-300">
                      {item.diseaseConfidence !== null
                        ? formatPercent(item.diseaseConfidence)
                        : item.plantConfidence !== null
                          ? formatPercent(item.plantConfidence)
                          : ''}
                    </span>
                    <Button
                      variant="outline"
                      size="sm"
                      leftIcon={<Eye className="h-3.5 w-3.5" />}
                      onClick={() => void openHistoryReport(item.id, item.hasImage)}
                    >
                      Open
                    </Button>
                    <button
                      type="button"
                      onClick={() => {
                        void deleteDiagnosisRecord(item.id)
                          .then(() => showToast('Diagnosis removed from history.', 'info'))
                          .catch(() => showToast(t.errors.generic, 'error'))
                      }}
                      className="rounded-lg p-1.5 text-charcoal-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40"
                      title="Delete record"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>

        {/* Active Farm Card */}
        <Card className="space-y-4 lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                Active Farm Profile
              </h3>
              <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                Synced with your account database
              </p>
            </div>
            <Link to="/farms">
              <Button variant="ghost" size="sm">
                Manage
              </Button>
            </Link>
          </div>

          {activeFarm ? (
            <div className="space-y-3">
              <div className="rounded-xl bg-mint-50/75 p-4 dark:bg-[#0e1a13]">
                <div className="flex items-center justify-between gap-2">
                  <p className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                    {activeFarm.name}
                  </p>
                  <Badge variant="green">
                    <CheckCircle2 className="h-3 w-3" />
                    Active
                  </Badge>
                </div>
                <p className="mt-1 flex items-center gap-1.5 text-xs text-charcoal-500 dark:text-emerald-200/70">
                  <MapPin className="h-3.5 w-3.5" />
                  {activeFarm.location}
                </p>
                <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-lg bg-white p-2.5 dark:bg-[#111c16]">
                    <span className="text-charcoal-400">Size</span>
                    <p className="font-semibold text-charcoal-900 dark:text-white">
                      {activeFarm.sizeAcres} acres
                    </p>
                  </div>
                  <div className="rounded-lg bg-white p-2.5 dark:bg-[#111c16]">
                    <span className="text-charcoal-400">Soil</span>
                    <p className="truncate font-semibold text-charcoal-900 dark:text-white">
                      {activeFarm.soilType}
                    </p>
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {activeFarm.crops.map((crop) => (
                    <Badge key={crop} variant="green">
                      {crop}
                    </Badge>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-[#C7D8C9] p-4 text-xs text-charcoal-500 dark:border-emerald-900">
              No farm profile saved yet.{' '}
              <Link to="/farms" className="font-semibold text-forest-800 hover:underline dark:text-mint-300">
                Add one now
              </Link>
              .
            </div>
          )}

          {cropChartData.length > 0 && (
            <div className="space-y-2 pt-1">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/60">
                Cultivated Crops Across Saved Farms
              </p>
              <div className="h-36 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cropChartData} margin={{ top: 4, right: 6, left: -18, bottom: 0 }}>
                    <XAxis dataKey="crop" tick={{ fontSize: 11, fill: '#6E8076' }} />
                    <YAxis tick={{ fontSize: 11, fill: '#6E8076' }} />
                    <Tooltip
                      formatter={(v: number) => [`${v} acres`, 'Area']}
                      contentStyle={{ borderRadius: '10px', fontSize: '12px' }}
                    />
                    <Bar dataKey="acres" fill="#2E7D32" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </Card>
      </div>

      {/* Saved Diagnosis Detail Modal */}
      {(detailLoading || selectedDetail) && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-charcoal-900/60 p-4 backdrop-blur-xs">
          <div className="max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-3xl border border-[#DCE7DD] bg-canvas p-5 shadow-2xl sm:p-6 dark:border-emerald-900 dark:bg-[#0c1410]">
            <div className="mb-4 flex items-center justify-between gap-3 border-b border-[#DCE7DD] pb-3 dark:border-emerald-950">
              <div>
                <h3 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
                  {selectedDetail?.plant_name || 'Saved Crop Diagnosis Report'}
                </h3>
                {selectedDetail && (
                  <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                    Saved {formatDateTime(selectedDetail.created_at)} · {selectedDetail.filename}
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={closeHistoryModal}
                className="rounded-xl p-2 text-charcoal-500 hover:bg-mint-100 dark:text-emerald-200 dark:hover:bg-forest-900/50"
                aria-label="Close saved report"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {detailLoading ? (
              <div className="flex items-center justify-center gap-2 py-16 text-sm text-charcoal-600">
                <Loader2 className="h-5 w-5 animate-spin" />
                <span>Loading saved 8-section diagnosis report…</span>
              </div>
            ) : selectedDetail?.report ? (
              <DiseaseResultPanel
                result={selectedDetail.report}
                previewUrl={selectedImageUrl}
                language={selectedDetail.language}
                diagnosisId={selectedDetail.id}
              />
            ) : (
              <p className="text-sm text-charcoal-600 dark:text-emerald-200/80">
                {selectedDetail?.summary}
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
