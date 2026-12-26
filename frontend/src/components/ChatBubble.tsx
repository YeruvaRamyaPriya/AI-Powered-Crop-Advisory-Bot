import { useState } from 'react'
import { AlertTriangle, Bot, Check, Copy, ShieldCheck, User } from 'lucide-react'
import type { ChatMessageItem } from '../types/app'
import { formatRelativeTime } from '../utils/formatters'
import { SourceCitationList } from './SourceCitationList'
import { Badge } from './ui/Badge'

function renderFormattedText(content: string) {
  const lines = content.split('\n')
  return lines.map((line, i) => {
    // Simple bold rendering for **text**
    const parts = line.split(/(\*\*[^*]+\*\*)/g).map((part, j) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return (
          <strong key={j} className="font-semibold">
            {part.slice(2, -2)}
          </strong>
        )
      }
      return <span key={j}>{part}</span>
    })
    return (
      <span key={i}>
        {parts}
        {i < lines.length - 1 && <br />}
      </span>
    )
  })
}

export function ChatBubble({ message }: { message: ChatMessageItem }) {
  const [copied, setCopied] = useState(false)
  const isUser = message.role === 'user'

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      // Ignore clipboard failure
    }
  }

  return (
    <div className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}>
      {!isUser && (
        <div
          className={`mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${
            message.error
              ? 'bg-red-100 text-red-700 dark:bg-red-950/70 dark:text-red-300'
              : 'bg-forest-800 text-white dark:bg-leaf-600'
          }`}
        >
          <Bot className="h-5 w-5" />
        </div>
      )}

      <div className={`max-w-[88%] space-y-2 sm:max-w-[78%] ${isUser ? 'items-end' : 'items-start'}`}>
        <div
          className={`rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm ${
            isUser
              ? 'rounded-tr-md bg-forest-800 text-white dark:bg-leaf-600'
              : message.error
                ? 'rounded-tl-md border border-red-200 bg-red-50 text-red-900 dark:border-red-800/80 dark:bg-red-950/50 dark:text-red-100'
                : 'rounded-tl-md border border-[#DCE7DD] bg-white text-charcoal-900 dark:border-emerald-950 dark:bg-[#111c16] dark:text-emerald-50'
          }`}
        >
          {!isUser && !message.error && (
            <div className="mb-2 flex flex-wrap items-center gap-2">
              {message.ragGrounded ? (
                <Badge variant="green" className="py-0 text-[10px]">
                  <ShieldCheck className="h-3 w-3" />
                  RAG Grounded
                </Badge>
              ) : message.knowledgeBaseStatus === 'no_relevant_evidence' ? (
                <Badge variant="amber" className="py-0 text-[10px]">
                  <AlertTriangle className="h-3 w-3" />
                  No Direct KB Evidence
                </Badge>
              ) : message.knowledgeBaseStatus === 'retrieval_unavailable' ? (
                <Badge variant="amber" className="py-0 text-[10px]">
                  Retrieval Unavailable
                </Badge>
              ) : message.knowledgeBaseStatus === 'disabled' ? (
                <Badge variant="slate" className="py-0 text-[10px]">
                  RAG Disabled
                </Badge>
              ) : null}
              {message.model && (
                <span className="text-[10px] font-medium text-charcoal-400 dark:text-emerald-200/50">
                  {message.model}
                </span>
              )}
            </div>
          )}

          <div className="whitespace-pre-wrap break-words">{renderFormattedText(message.content)}</div>

          {!isUser && message.evidenceNotice && (
            <p className="mt-2.5 rounded-lg border border-amber-200/80 bg-amber-50/70 px-2.5 py-1.5 text-xs text-amber-900 dark:border-amber-800/50 dark:bg-amber-950/35 dark:text-amber-200">
              {message.evidenceNotice}
            </p>
          )}
        </div>

        {!isUser && message.sources && message.sources.length > 0 && (
          <SourceCitationList sources={message.sources} />
        )}

        <div
          className={`flex items-center gap-2 px-1 text-[11px] text-charcoal-400 dark:text-emerald-200/50 ${
            isUser ? 'justify-end' : 'justify-start'
          }`}
        >
          <span>{formatRelativeTime(message.timestamp)}</span>
          {!isUser && !message.error && (
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-mint-100 hover:text-forest-800 dark:hover:bg-forest-900/50 dark:hover:text-mint-200"
              aria-label="Copy message"
            >
              {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
          )}
        </div>
      </div>

      {isUser && (
        <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-mint-200 text-forest-900 dark:bg-forest-800 dark:text-mint-100">
          <User className="h-5 w-5" />
        </div>
      )}
    </div>
  )
}
