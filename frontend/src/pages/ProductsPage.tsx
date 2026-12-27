import { useCallback, useEffect, useState } from 'react'
import { ExternalLink, PackageCheck, RefreshCw, Search, ShieldAlert, ShieldCheck } from 'lucide-react'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Input } from '../components/ui/Input'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import { ApiClientError, listProducts, type ProductRecord } from '../services'
import { getFriendlyErrorMessage } from '../utils/uiI18n'

function isSafeHttpUrl(raw: string | null | undefined): string | null {
  if (!raw) return null
  const trimmed = raw.trim()
  if (!trimmed) return null
  try {
    const parsed = new URL(trimmed)
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? parsed.toString() : null
  } catch {
    return null
  }
}

function parseSourceLinks(raw: string | null | undefined): string[] {
  if (!raw) return []
  return raw
    .split('|')
    .map((part) => isSafeHttpUrl(part))
    .filter((url): url is string => Boolean(url))
}

function ProductThumbnail({
  imageUrl,
  productName,
}: {
  imageUrl?: string | null
  productName: string
}) {
  const [failed, setFailed] = useState(false)
  const safeUrl = !failed ? isSafeHttpUrl(imageUrl) : null

  return (
    <div className="flex h-24 w-24 shrink-0 items-center justify-center overflow-hidden rounded-xl border border-[#DCE7DD] bg-white p-2 dark:border-emerald-900 dark:bg-[#0f1a14]">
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
        <div className="flex flex-col items-center justify-center gap-1 text-center text-charcoal-400 dark:text-emerald-200/50">
          <PackageCheck className="h-7 w-7 text-leaf-500/70 dark:text-mint-300/60" />
          <span className="text-[9px] font-medium leading-tight">No image</span>
        </div>
      )}
    </div>
  )
}

export function ProductsPage() {
  const { settings } = useApp()
  const { showToast } = useToast()

  const [products, setProducts] = useState<ProductRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [targetCrop, setTargetCrop] = useState('')
  const [targetDisease, setTargetDisease] = useState('')
  const [verifiedOnly, setVerifiedOnly] = useState(true)

  const loadProducts = useCallback(async () => {
    setLoading(true)
    try {
      const rows = await listProducts({
        search: search.trim() || undefined,
        target_crop: targetCrop.trim() || undefined,
        target_disease: targetDisease.trim() || undefined,
        verified_only: verifiedOnly,
        limit: 100,
      })
      setProducts(rows)
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      showToast(getFriendlyErrorMessage(apiErr, settings.language), 'error')
    } finally {
      setLoading(false)
    }
  }, [search, settings.language, showToast, targetCrop, targetDisease, verifiedOnly])

  useEffect(() => {
    void loadProducts()
  }, [loadProducts])

  return (
    <div className="space-y-6 animate-fade-up">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 dark:text-white">
            Agricultural Products
          </h2>
          <p className="mt-1 text-sm text-charcoal-500 dark:text-emerald-200/75">
            Browse verified agricultural inputs stored in MySQL. Only verified products can be
            linked to diagnosis recommendations.
          </p>
        </div>

        <Button
          variant="outline"
          size="sm"
          leftIcon={<RefreshCw className="h-4 w-4" />}
          onClick={() => void loadProducts()}
          disabled={loading}
        >
          Refresh
        </Button>
      </div>

      {/* Advisory banner */}
      <div className="flex items-start gap-2.5 rounded-2xl border border-amber-200 bg-amber-50/80 px-4 py-3 text-xs leading-relaxed text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-100">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700 dark:text-amber-300" />
        <span>
          Always prioritize non-chemical IPM practices first. Follow the printed product label and
          consult your local KVK or agricultural officer before applying any pesticide or input.
        </span>
      </div>

      {/* Search & Filters */}
      <Card className="space-y-4">
        <div className="grid gap-3 md:grid-cols-3">
          <Input
            id="prod-search"
            label="Search products"
            placeholder="Name, brand, or active ingredient…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            leftIcon={<Search className="h-4 w-4" />}
          />
          <Input
            id="prod-crop"
            label="Target crop"
            placeholder="e.g., Tomato"
            value={targetCrop}
            onChange={(e) => setTargetCrop(e.target.value)}
          />
          <Input
            id="prod-disease"
            label="Target disease / pest"
            placeholder="e.g., Early Blight"
            value={targetDisease}
            onChange={(e) => setTargetDisease(e.target.value)}
          />
        </div>

        <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-charcoal-700 dark:text-emerald-100">
          <input
            type="checkbox"
            checked={verifiedOnly}
            onChange={(e) => setVerifiedOnly(e.target.checked)}
            className="rounded border-[#CBD8CD] text-forest-800"
          />
          <span>Show verified products only</span>
        </label>
      </Card>

      {loading ? (
        <Card className="py-10 text-center text-sm text-charcoal-500">Loading products…</Card>
      ) : products.length === 0 ? (
        <Card className="flex flex-col items-center justify-center py-12 text-center">
          <PackageCheck className="mb-3 h-10 w-10 text-leaf-500/70 dark:text-mint-300/60" />
          <p className="text-sm font-semibold text-charcoal-900 dark:text-white">
            No matching products found
          </p>
          <p className="mt-1 max-w-md text-xs text-charcoal-500 dark:text-emerald-200/70">
            KrishiMitra AI never fabricates product efficacy, dosage, or safety instructions. Check
            with your local KVK officer or approved catalog administrator.
          </p>
        </Card>
      ) : (
        <div className="grid gap-5 md:grid-cols-2">
          {products.map((product) => {
            const sourceLinks = parseSourceLinks(product.source)
            return (
              <Card key={product.id} className="space-y-3">
                <div className="flex items-start gap-3.5">
                  <ProductThumbnail
                    imageUrl={product.image_url}
                    productName={product.product_name}
                  />
                  <div className="min-w-0 flex-1 space-y-1.5">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                          {product.product_name}
                        </h3>
                        {(product.brand || product.manufacturer) && (
                          <p className="text-xs text-charcoal-500 dark:text-emerald-200/70">
                            {[product.brand, product.manufacturer].filter(Boolean).join(' · ')}
                          </p>
                        )}
                      </div>
                      {product.is_verified ? (
                        <Badge variant="green" className="shrink-0">
                          <ShieldCheck className="h-3 w-3" />
                          Verified
                        </Badge>
                      ) : (
                        <Badge variant="slate" className="shrink-0">
                          Unverified
                        </Badge>
                      )}
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      {product.product_category && (
                        <Badge variant="slate">{product.product_category}</Badge>
                      )}
                      {product.target_crop && <Badge variant="green">{product.target_crop}</Badge>}
                      {product.target_disease && (
                        <Badge variant="amber">{product.target_disease}</Badge>
                      )}
                    </div>
                  </div>
                </div>

                {product.active_ingredient && (
                  <p className="text-xs text-charcoal-700 dark:text-emerald-100">
                    <strong>Active ingredient:</strong> {product.active_ingredient}
                  </p>
                )}
                {product.description ? (
                  <p className="text-xs leading-relaxed text-charcoal-600 dark:text-emerald-200/80">
                    {product.description}
                  </p>
                ) : (
                  <p className="text-xs italic text-charcoal-400 dark:text-emerald-200/50">
                    Description not available.
                  </p>
                )}
                <p className="text-xs leading-relaxed text-charcoal-600 dark:text-emerald-200/80">
                  <strong>Usage (manufacturer/source):</strong>{' '}
                  {product.usage_instructions ||
                    'Not specified — follow the printed product label and consult your local KVK officer.'}
                </p>
                {product.safety_precautions ? (
                  <p className="rounded-lg bg-amber-50/70 p-2.5 text-xs text-amber-950 dark:bg-amber-950/30 dark:text-amber-100">
                    <strong>Safety precautions:</strong> {product.safety_precautions}
                  </p>
                ) : (
                  <p className="rounded-lg bg-canvas px-2.5 py-2 text-[11px] text-charcoal-500 dark:bg-[#0e1712] dark:text-emerald-200/60">
                    <strong>Safety precautions:</strong> Not stored in catalog — read the printed
                    product label and follow standard PPE precautions before handling.
                  </p>
                )}
                {sourceLinks.length > 0 ? (
                  <div className="flex flex-wrap items-center gap-2 text-[11px] text-charcoal-500 dark:text-emerald-200/65">
                    <span className="font-medium">Sources:</span>
                    {sourceLinks.map((url) => {
                      let host = url
                      try {
                        host = new URL(url).hostname.replace(/^www\./, '')
                      } catch {
                        // keep raw URL
                      }
                      return (
                        <a
                          key={url}
                          href={url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-forest-700 hover:underline dark:text-mint-300"
                        >
                          {host}
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )
                    })}
                  </div>
                ) : product.source ? (
                  <p className="text-[11px] text-charcoal-400">Source: {product.source}</p>
                ) : null}
              </Card>
            )
          })}
        </div>
      )}
    </div>
  )
}
