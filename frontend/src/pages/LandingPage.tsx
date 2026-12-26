import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  BookOpenCheck,
  CheckCircle2,
  Globe2,
  Leaf,
  MessageSquareText,
  Microscope,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Sprout,
  UploadCloud,
} from 'lucide-react'
import heroFarmImg from '../assets/hero-farm.jpg'
import leafAnalysisImg from '../assets/leaf-analysis.jpg'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { useApp } from '../context/AppContext'
import { BIOCLIP_CROP_CATALOG, CROP_CATEGORY_GROUPS } from '../utils/cropCatalog'
import { UI_TEXT } from '../utils/uiI18n'

const FEATURES = [
  {
    icon: ScanSearch,
    title: 'Two-Stage Plant Identification',
    description:
      'Every photograph is first verified against a 32-species Indian crop catalog using BioCLIP before any disease check is allowed.',
  },
  {
    icon: ShieldCheck,
    title: 'Uncertainty-Aware Disease Detection',
    description:
      'Crop-conditioned classification with calibrated confidence, margin checks, and out-of-distribution warnings so uncertain guesses are never shown as diagnoses.',
  },
  {
    icon: MessageSquareText,
    title: 'Multilingual AI Assistant',
    description:
      'Ask questions in English, Hindi, or Telugu. Our Groq-powered assistant answers in your language and clearly discloses when evidence is unavailable.',
  },
  {
    icon: BookOpenCheck,
    title: 'RAG Agricultural Knowledge Base',
    description:
      'Semantic search across ingested agricultural manuals with page numbers, issuing institutions, and similarity scores.',
  },
]

const HOW_IT_WORKS = [
  {
    step: '01',
    icon: UploadCloud,
    title: 'Upload a Clear Plant Photo',
    description:
      'Capture or drag-and-drop a leaf, fruit, flower, or whole-plant photo (JPEG, PNG, or WEBP up to 10 MB).',
  },
  {
    step: '02',
    icon: Leaf,
    title: 'Verify the Plant Species',
    description:
      'BioCLIP identifies the species and checks uncertainty gates. If identification is uncertain, disease detection stays safely locked.',
  },
  {
    step: '03',
    icon: Microscope,
    title: 'Run Crop-Conditioned Analysis',
    description:
      'Once verified, supported crops are screened strictly against their own disease classes with calibrated probabilities.',
  },
  {
    step: '04',
    icon: BookOpenCheck,
    title: 'Receive Grounded Guidance',
    description:
      'Review preventive, biological, and cultural guidance backed by retrieved knowledge-base passages and exact citations.',
  },
]

export function LandingPage() {
  const [selectedGroup, setSelectedGroup] = useState('all')
  const { user, settings } = useApp()
  const t = UI_TEXT[settings.language] ?? UI_TEXT.en

  const visibleCrops =
    selectedGroup === 'all'
      ? BIOCLIP_CROP_CATALOG
      : BIOCLIP_CROP_CATALOG.filter((crop) => {
          const group = CROP_CATEGORY_GROUPS.find((g) => g.key === selectedGroup)
          return group ? group.categories.includes(crop.category) : true
        })

  return (
    <div className="overflow-x-clip">
      {/* Hero Section */}
      <section className="relative border-b border-[#DCE7DD]/80 bg-gradient-to-b from-mint-50/90 via-canvas to-canvas dark:border-emerald-950 dark:from-[#0f1d15] dark:via-[#0c1410] dark:to-[#0c1410]">
        <div className="mx-auto grid max-w-7xl items-center gap-12 px-4 py-14 sm:px-6 lg:grid-cols-12 lg:gap-10 lg:px-8 lg:py-20">
          <div className="space-y-7 lg:col-span-6 animate-fade-up">
            <Badge variant="green" className="px-3 py-1">
              <Sparkles className="h-3.5 w-3.5" />
              {t.welcome.badge}
            </Badge>

            <h1 className="font-display text-4xl font-extrabold leading-[1.12] tracking-tight text-charcoal-900 sm:text-5xl lg:text-[3.4rem] dark:text-white">
              {t.welcome.titlePrefix}
              <span className="bg-gradient-to-r from-forest-800 to-leaf-500 bg-clip-text text-transparent dark:from-mint-300 dark:to-leaf-400">
                {t.welcome.titleHighlight}
              </span>
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-charcoal-600 sm:text-lg dark:text-emerald-100/80">
              {t.welcome.subtitle}
            </p>

            <div className="flex flex-wrap items-center gap-3.5">
              {user ? (
                <Link to="/dashboard">
                  <Button size="lg" rightIcon={<ArrowRight className="h-5 w-5" />}>
                    {t.welcome.goDashboardBtn}
                  </Button>
                </Link>
              ) : (
                <>
                  <Link to="/register">
                    <Button size="lg" rightIcon={<ArrowRight className="h-5 w-5" />}>
                      {t.welcome.createAccountBtn}
                    </Button>
                  </Link>
                  <Link to="/login">
                    <Button variant="outline" size="lg">
                      {t.welcome.signInBtn}
                    </Button>
                  </Link>
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-x-6 gap-y-2.5 pt-2 text-sm text-charcoal-600 dark:text-emerald-200/75">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4 text-leaf-600 dark:text-mint-300" />
                32-species crop catalog
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4 text-leaf-600 dark:text-mint-300" />
                English · हिन्दी · తెలుగు
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4 text-leaf-600 dark:text-mint-300" />
                RAG source citations
              </span>
            </div>
          </div>

          <div className="relative lg:col-span-6">
            <div className="relative overflow-hidden rounded-3xl border border-[#D4E3D6] bg-white p-2 shadow-[0_24px_60px_-20px_rgba(20,83,45,0.28)] dark:border-emerald-900 dark:bg-[#111c16]">
              <img
                src={heroFarmImg}
                alt="Sunlit green Indian terraced rice and vegetable farm at golden hour"
                className="aspect-[16/10] w-full rounded-2xl object-cover"
              />
              {/* Floating calm editorial badges */}
              <div className="absolute bottom-5 left-5 right-5 flex flex-wrap items-end justify-between gap-3">
                <div className="rounded-2xl border border-white/60 bg-white/92 px-4 py-3 shadow-lg backdrop-blur-md dark:border-emerald-800/70 dark:bg-[#0f1d15]/92">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-leaf-600 dark:text-mint-300">
                    Two-Stage Safety Gate
                  </p>
                  <p className="mt-0.5 text-sm font-bold text-charcoal-900 dark:text-white">
                    Plant Verified → Disease Check → RAG Advice
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Features */}
      <section id="features" className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8 lg:py-24">
        <div className="mx-auto max-w-2xl text-center">
          <Badge variant="green">Platform Capabilities</Badge>
          <h2 className="mt-3 font-display text-3xl font-extrabold tracking-tight text-charcoal-900 sm:text-4xl dark:text-white">
            Built for accuracy, clarity, and farmer trust
          </h2>
          <p className="mt-3 text-base text-charcoal-500 dark:text-emerald-100/75">
            Instead of black-box guesses, KrishiMitra AI verifies species first, surfaces
            uncertainty honestly, and cites real agricultural documents.
          </p>
        </div>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map((feature) => {
            const Icon = feature.icon
            return (
              <Card key={feature.title} hoverable className="flex flex-col gap-4">
                <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
                  <Icon className="h-6 w-6" />
                </div>
                <div>
                  <h3 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
                    {feature.title}
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-charcoal-500 dark:text-emerald-200/75">
                    {feature.description}
                  </p>
                </div>
              </Card>
            )
          })}
        </div>
      </section>

      {/* How It Works */}
      <section
        id="how-it-works"
        className="border-y border-[#DCE7DD] bg-white py-16 lg:py-24 dark:border-emerald-950 dark:bg-[#0f1913]"
      >
        <div className="mx-auto grid max-w-7xl items-center gap-12 px-4 sm:px-6 lg:grid-cols-12 lg:px-8">
          <div className="lg:col-span-5">
            <Badge variant="green">How It Works</Badge>
            <h2 className="mt-3 font-display text-3xl font-extrabold tracking-tight text-charcoal-900 sm:text-4xl dark:text-white">
              From leaf photo to verified guidance in four steps
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-charcoal-500 sm:text-base dark:text-emerald-100/75">
              Disease classification never runs on an uncertain or unsupported plant image. Every
              stage communicates its confidence transparently.
            </p>
            <div className="mt-7 overflow-hidden rounded-2xl border border-[#DCE7DD] shadow-md dark:border-emerald-900">
              <img
                src={leafAnalysisImg}
                alt="Close-up macro photo of a healthy green tomato leaf with morning dew drops"
                className="aspect-[4/3] w-full object-cover"
              />
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:col-span-7">
            {HOW_IT_WORKS.map((item) => {
              const Icon = item.icon
              return (
                <div
                  key={item.step}
                  className="rounded-2xl border border-[#E0EBE1] bg-canvas p-5 transition hover:border-leaf-400/50 dark:border-emerald-950 dark:bg-[#111c16]"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-forest-800 text-white dark:bg-leaf-600">
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className="font-display text-2xl font-extrabold text-mint-300 dark:text-emerald-900">
                      {item.step}
                    </span>
                  </div>
                  <h3 className="mt-4 font-display text-base font-bold text-charcoal-900 dark:text-white">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-charcoal-500 dark:text-emerald-200/75">
                    {item.description}
                  </p>
                </div>
              )
            })}
          </div>
        </div>
      </section>

      {/* Supported Crops Catalog */}
      <section id="crops" className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8 lg:py-24">
        <div className="flex flex-col justify-between gap-5 md:flex-row md:items-end">
          <div className="max-w-2xl">
            <Badge variant="green">Curated Plant Catalog</Badge>
            <h2 className="mt-3 font-display text-3xl font-extrabold tracking-tight text-charcoal-900 sm:text-4xl dark:text-white">
              32 Indian agricultural crops & plants
            </h2>
            <p className="mt-2 text-sm text-charcoal-500 sm:text-base dark:text-emerald-100/75">
              BioCLIP identifies plants across these 32 species. Live disease-model coverage is
              loaded directly from <code className="rounded bg-mint-100 px-1.5 py-0.5 text-xs text-forest-900 dark:bg-forest-900/60 dark:text-mint-200">/api/disease/supported-crops</code> inside the diagnosis studio.
            </p>
          </div>
          <Link to="/diagnose">
            <Button variant="outline" size="sm" rightIcon={<ArrowRight className="h-4 w-4" />}>
              View Disease Model Coverage
            </Button>
          </Link>
        </div>

        <div className="mt-7 flex flex-wrap gap-2">
          {CROP_CATEGORY_GROUPS.map((group) => (
            <button
              key={group.key}
              type="button"
              onClick={() => setSelectedGroup(group.key)}
              className={`cursor-pointer rounded-full px-4 py-1.5 text-xs font-semibold transition ${
                selectedGroup === group.key
                  ? 'bg-forest-800 text-white shadow-sm dark:bg-leaf-600'
                  : 'border border-[#D5E2D6] bg-white text-charcoal-700 hover:bg-mint-50 dark:border-emerald-900 dark:bg-[#111c16] dark:text-emerald-100'
              }`}
            >
              {group.label}
            </button>
          ))}
        </div>

        <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
          {visibleCrops.map((crop) => (
            <div
              key={crop.plantName}
              className="rounded-xl border border-[#DCE7DD] bg-white p-3.5 transition hover:border-leaf-400/60 hover:bg-mint-50/40 dark:border-emerald-950 dark:bg-[#111c16]"
            >
              <div className="flex items-center gap-2">
                <Sprout className="h-4 w-4 shrink-0 text-leaf-600 dark:text-mint-300" />
                <span className="truncate text-sm font-semibold text-charcoal-900 dark:text-white">
                  {crop.plantName}
                </span>
              </div>
              <p className="mt-1 truncate text-[11px] italic text-charcoal-400 dark:text-emerald-200/55">
                {crop.scientificName}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* AI Assistant Intro */}
      <section
        id="assistant"
        className="mx-auto max-w-7xl px-4 pb-20 sm:px-6 lg:px-8"
      >
        <div className="overflow-hidden rounded-3xl bg-gradient-to-br from-forest-900 via-forest-800 to-leaf-600 p-8 text-white shadow-xl shadow-forest-950/20 sm:p-12 lg:p-14">
          <div className="grid items-center gap-8 lg:grid-cols-12">
            <div className="space-y-5 lg:col-span-7">
              <div className="inline-flex items-center gap-2 rounded-full bg-white/15 px-3.5 py-1 text-xs font-semibold text-mint-100 backdrop-blur-xs">
                <Globe2 className="h-3.5 w-3.5" />
                Multilingual RAG Chatbot · Groq Powered
              </div>
              <h2 className="font-display text-3xl font-extrabold leading-tight sm:text-4xl">
                Ask farming questions in English, हिन्दी, or తెలుగు
              </h2>
              <p className="max-w-xl text-sm leading-relaxed text-mint-100/90 sm:text-base">
                Our assistant searches ingested agricultural documents first, then answers in your
                language with exact titles, organizations, and page citations. When no document
                matches, it tells you honestly rather than inventing chemical advice.
              </p>
              <div className="flex flex-wrap gap-3 pt-1">
                <Link to="/chat">
                  <Button
                    variant="secondary"
                    size="lg"
                    className="bg-white text-forest-900 hover:bg-mint-50"
                    rightIcon={<ArrowRight className="h-4 w-4" />}
                  >
                    Open AI Assistant
                  </Button>
                </Link>
                <Link to="/knowledge">
                  <Button
                    variant="ghost"
                    size="lg"
                    className="border border-white/25 text-white hover:bg-white/10 hover:text-white"
                  >
                    Search Knowledge Base
                  </Button>
                </Link>
              </div>
            </div>

            <div className="space-y-3 rounded-2xl border border-white/15 bg-white/10 p-5 backdrop-blur-md lg:col-span-5">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-mint-200">
                Sample Prompts You Can Ask
              </p>
              {[
                'How can I manage early blight in tomato using preventive methods?',
                'धान की फसल में एकीकृत कीट प्रबंधन (IPM) कैसे करें?',
                'వరి పంటలో సమగ్ర సస్యరక్షణ పద్ధతులు ఏవి?',
              ].map((prompt) => (
                <div
                  key={prompt}
                  className="rounded-xl bg-white/12 px-3.5 py-2.5 text-sm text-white"
                >
                  “{prompt}”
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
