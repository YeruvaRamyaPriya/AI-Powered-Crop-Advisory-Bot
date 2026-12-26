import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  AlertCircle,
  BookOpen,
  Building2,
  Calendar,
  ExternalLink,
  FileText,
  Loader2,
  RefreshCw,
  Search,
  Sprout,
} from 'lucide-react'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Select } from '../components/ui/Input'
import { ApiClientError, searchKnowledge } from '../services'
import type { KnowledgeSearchResponse } from '../types/api'
import { BIOCLIP_CROP_CATALOG } from '../utils/cropCatalog'
import { formatScore, isSafeHttpUrl } from '../utils/formatters'

const QUICK_TOPICS = [
  'Integrated pest management in tomato',
  'Rice blast and leaf folder management',
  'Chilli leaf curl virus prevention',
  'Soil moisture conservation in cotton',
  'Healthy nursery management for vegetables',
]

export function KnowledgePage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const initialQuery = searchParams.get('q') ?? ''

  const [query, setQuery] = useState(initialQuery)
  const [cropFilter, setCropFilter] = useState('')
  const [topK, setTopK] = useState(5)

  const [isSearching, setIsSearching] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [response, setResponse] = useState<KnowledgeSearchResponse | null>(null)

  const runSearch = useCallback(
    async (rawQuery: string, selectedCrop: string, limit: number) => {
      const cleaned = rawQuery.trim()
      if (!cleaned) return

      const composedQuery =
        selectedCrop && !cleaned.toLowerCase().includes(selectedCrop.toLowerCase())
          ? `${selectedCrop}: ${cleaned}`
          : cleaned

      setIsSearching(true)
      setError(null)
      try {
        const data = await searchKnowledge({ query: composedQuery, top_k: limit })
        setResponse(data)
      } catch (err) {
        const apiErr = err instanceof ApiClientError ? err : null
        setError(apiErr?.message || 'Unable to search the knowledge base right now.')
        setResponse(null)
      } finally {
        setIsSearching(false)
      }
    },
    [],
  )

  useEffect(() => {
    if (initialQuery.trim()) {
      void runSearch(initialQuery, '', topK)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    if (!query.trim()) return
    setSearchParams({ q: query.trim() })
    void runSearch(query, cropFilter, topK)
  }

  return (
    <div className="space-y-6 animate-fade-up">
      <div>
        <h2 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 dark:text-white">
          Agricultural Knowledge Base
        </h2>
        <p className="mt-1 text-sm text-charcoal-500 dark:text-emerald-200/75">
          Semantic RAG search across ingested agricultural manuals in English, हिन्दी, or తెలుగు via{' '}
          <code className="rounded bg-mint-100 px-1.5 py-0.5 text-xs text-forest-900 dark:bg-forest-900/60 dark:text-mint-200">
            POST /api/knowledge/search
          </code>
          .
        </p>
      </div>

      {/* Search Card */}
      <Card className="space-y-4">
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-charcoal-400" />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search pests, diseases, irrigation, soil care, or IPM practices…"
                className="w-full rounded-xl border border-[#CBD8CD] bg-canvas py-3 pl-11 pr-4 text-sm text-charcoal-900 placeholder:text-charcoal-400 focus:border-forest-700 focus:bg-white focus:outline-none focus:ring-2 focus:ring-forest-700/15 dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-50"
              />
            </div>
            <Button
              type="submit"
              size="lg"
              loading={isSearching}
              disabled={!query.trim()}
              leftIcon={<Search className="h-4 w-4" />}
            >
              Search
            </Button>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Select
              id="kb-crop"
              label="Optional crop focus"
              value={cropFilter}
              onChange={(e) => setCropFilter(e.target.value)}
            >
              <option value="">All crops</option>
              {BIOCLIP_CROP_CATALOG.map((crop) => (
                <option key={crop.plantName} value={crop.plantName}>
                  {crop.plantName}
                </option>
              ))}
            </Select>

            <Select
              id="kb-topk"
              label="Maximum passages (top_k)"
              value={String(topK)}
              onChange={(e) => setTopK(Number(e.target.value))}
            >
              {[3, 5, 8, 10, 15].map((n) => (
                <option key={n} value={String(n)}>
                  Top {n} passages
                </option>
              ))}
            </Select>
          </div>
        </form>

        <div className="flex flex-wrap items-center gap-2 pt-1">
          <span className="text-xs font-medium text-charcoal-400">Try:</span>
          {QUICK_TOPICS.map((topic) => (
            <button
              key={topic}
              type="button"
              onClick={() => {
                setQuery(topic)
                setSearchParams({ q: topic })
                void runSearch(topic, cropFilter, topK)
              }}
              className="cursor-pointer rounded-full border border-[#D5E2D6] bg-mint-50/60 px-3 py-1 text-xs font-medium text-forest-900 transition hover:bg-mint-100 dark:border-emerald-900 dark:bg-[#0e1913] dark:text-mint-200 dark:hover:bg-forest-900/60"
            >
              {topic}
            </button>
          ))}
        </div>
      </Card>

      {/* Error */}
      {error && (
        <div
          role="alert"
          className="flex flex-wrap items-start justify-between gap-3 rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-900 dark:border-red-800/80 dark:bg-red-950/50 dark:text-red-100"
        >
          <div className="flex min-w-0 items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600 dark:text-red-400" />
            <p>{error}</p>
          </div>
          {query.trim() && !isSearching && (
            <Button
              variant="outline"
              size="sm"
              leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
              onClick={() => void runSearch(query, cropFilter, topK)}
            >
              Retry
            </Button>
          )}
        </div>
      )}

      {/* Loading */}
      {isSearching && (
        <Card className="flex flex-col items-center justify-center gap-3 py-12 text-center">
          <Loader2 className="h-8 w-8 animate-spin text-forest-700 dark:text-mint-300" />
          <p className="text-sm font-medium text-charcoal-600 dark:text-emerald-200">
            Retrieving semantically relevant passages from FAISS…
          </p>
        </Card>
      )}

      {/* Results */}
      {!isSearching && response && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <div>
              <p className="text-sm font-semibold text-charcoal-900 dark:text-white">
                {response.total_results} matching{' '}
                {response.total_results === 1 ? 'passage' : 'passages'} for “{response.query}”
              </p>
              <p className="text-xs text-charcoal-500 dark:text-emerald-200/65">
                {response.message} · Embedding model: {response.embedding_model}
              </p>
            </div>
          </div>

          {response.results.length === 0 ? (
            <Card className="flex flex-col items-center justify-center py-12 text-center">
              <Sprout className="mb-3 h-10 w-10 text-leaf-500/70" />
              <p className="text-sm font-semibold text-charcoal-900 dark:text-white">
                No sufficiently relevant passages found
              </p>
              <p className="mt-1 max-w-md text-xs text-charcoal-500 dark:text-emerald-200/70">
                Try broader agricultural terms or remove the crop prefix. The backend intentionally
                returns zero results rather than weakly matching passages.
              </p>
            </Card>
          ) : (
            <div className="grid gap-4">
              {response.results.map((chunk, idx) => (
                <Card
                  key={`${chunk.document_name}-${chunk.page_number}-${chunk.chunk_index}-${idx}`}
                  className="space-y-3"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-2.5">
                      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
                        <FileText className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <h3 className="font-display text-sm font-bold text-charcoal-900 sm:text-base dark:text-white">
                          {chunk.document_title}
                        </h3>
                        <p className="text-xs text-charcoal-500 dark:text-emerald-200/65">
                          {chunk.document_name}
                        </p>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge variant="green">Page {chunk.page_number}</Badge>
                      <Badge variant="slate">
                        Similarity: {formatScore(chunk.similarity_score, 3)}
                      </Badge>
                      {chunk.ranking_score !== undefined && chunk.ranking_score !== null && (
                        <Badge variant="blue">Rank: {formatScore(chunk.ranking_score, 3)}</Badge>
                      )}
                    </div>
                  </div>

                  <p className="whitespace-pre-wrap rounded-xl bg-canvas p-4 text-sm leading-relaxed text-charcoal-800 dark:bg-[#0e1712] dark:text-emerald-50/90">
                    {chunk.chunk_text}
                  </p>

                  <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-charcoal-500 dark:text-emerald-200/65">
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                      {chunk.source_organization && (
                        <span className="inline-flex items-center gap-1">
                          <Building2 className="h-3.5 w-3.5" />
                          {chunk.source_organization}
                        </span>
                      )}
                      {chunk.publication_date && (
                        <span className="inline-flex items-center gap-1">
                          <Calendar className="h-3.5 w-3.5" />
                          {chunk.publication_date}
                        </span>
                      )}
                      {chunk.content_category && (
                        <span className="rounded bg-mint-50 px-2 py-0.5 text-[11px] font-medium text-forest-800 dark:bg-forest-900/50 dark:text-mint-200">
                          {chunk.content_category}
                        </span>
                      )}
                    </div>

                    {isSafeHttpUrl(chunk.source_url) && (
                      <a
                        href={chunk.source_url!}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 font-semibold text-forest-700 hover:underline dark:text-mint-300"
                      >
                        Source URL
                        <ExternalLink className="h-3.5 w-3.5" />
                      </a>
                    )}
                  </div>

                  <p className="text-[11px] italic text-charcoal-400 dark:text-emerald-200/50">
                    {chunk.provenance_notice}
                  </p>
                </Card>
              ))}
            </div>
          )}
        </div>
      )}

      {!isSearching && !response && !error && (
        <Card className="flex flex-col items-center justify-center py-14 text-center">
          <BookOpen className="mb-3 h-10 w-10 text-leaf-500/70" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Search verified agricultural literature
          </h3>
          <p className="mt-1.5 max-w-md text-xs leading-relaxed text-charcoal-500 dark:text-emerald-200/70">
            Enter a topic above or click one of the quick suggestions to retrieve grounded excerpts
            with document metadata, page numbers, and similarity scores.
          </p>
        </Card>
      )}
    </div>
  )
}
