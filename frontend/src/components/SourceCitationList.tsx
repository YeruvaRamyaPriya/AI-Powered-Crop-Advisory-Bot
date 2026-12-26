import { Building2, ExternalLink, FileText } from 'lucide-react'
import type { ChatSourceCitation } from '../types/api'
import { formatScore, isSafeHttpUrl } from '../utils/formatters'
import { Badge } from './ui/Badge'

export function SourceCitationList({
  sources,
  title = 'Source Citations',
}: {
  sources: ChatSourceCitation[]
  title?: string
}) {
  if (!sources || sources.length === 0) return null

  return (
    <div className="space-y-2">
      <p className="text-[11px] font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/60">
        {title} ({sources.length})
      </p>
      <div className="grid gap-2 sm:grid-cols-2">
        {sources.map((src, idx) => (
          <div
            key={`${src.document_title}-${src.page_number}-${idx}`}
            className="rounded-xl border border-[#DCE7DD] bg-mint-50/60 p-3 text-xs transition hover:border-leaf-400/50 dark:border-emerald-900/80 dark:bg-[#0e1a13]"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex min-w-0 items-start gap-2">
                <FileText className="mt-0.5 h-3.5 w-3.5 shrink-0 text-forest-700 dark:text-mint-300" />
                <span className="font-semibold leading-snug text-charcoal-900 dark:text-emerald-50">
                  {src.document_title}
                </span>
              </div>
              <Badge variant="green" className="shrink-0 px-2 py-0 text-[10px]">
                p. {src.page_number}
              </Badge>
            </div>
            <div className="mt-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] text-charcoal-500 dark:text-emerald-200/65">
              <span className="inline-flex items-center gap-1">
                <Building2 className="h-3 w-3" />
                {src.source_organization || 'Source org unspecified'}
              </span>
              <span>Similarity: {formatScore(src.similarity_score, 3)}</span>
            </div>
            {isSafeHttpUrl(src.source_url) && (
              <a
                href={src.source_url!}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-forest-700 hover:underline dark:text-mint-300"
              >
                Open source
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
