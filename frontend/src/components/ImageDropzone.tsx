import { useRef, useState, type DragEvent } from 'react'
import { Camera, ImagePlus, RefreshCw, Trash2, UploadCloud } from 'lucide-react'
import { formatFileSize } from '../utils/formatters'
import { Button } from './ui/Button'

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp']
const MAX_SIZE_BYTES = 10 * 1024 * 1024 // 10 MB matches backend validation

interface ImageDropzoneProps {
  file: File | null
  previewUrl: string | null
  isBusy?: boolean
  onFileSelect: (file: File) => void
  onFileClear: () => void
  onValidationError: (message: string) => void
}

export function ImageDropzone({
  file,
  previewUrl,
  isBusy = false,
  onFileSelect,
  onFileClear,
  onValidationError,
}: ImageDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [isDragging, setIsDragging] = useState(false)

  const validateAndSelect = (selected: File | undefined) => {
    if (!selected) return
    if (!ACCEPTED_TYPES.includes(selected.type)) {
      onValidationError('Unsupported image format. Please upload a JPEG, PNG, or WEBP image.')
      return
    }
    if (selected.size > MAX_SIZE_BYTES) {
      onValidationError('Image file exceeds the 10 MB backend upload limit.')
      return
    }
    if (selected.size === 0) {
      onValidationError('The selected file is empty. Please choose a valid plant photo.')
      return
    }
    onFileSelect(selected)
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.stopPropagation()
    setIsDragging(false)
    if (isBusy) return
    const droppedFile = event.dataTransfer.files?.[0]
    validateAndSelect(droppedFile)
  }

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    if (!isBusy) setIsDragging(true)
  }

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
  }

  const openPicker = () => {
    if (!isBusy) inputRef.current?.click()
  }

  return (
    <div className="space-y-3">
      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="hidden"
        onChange={(e) => {
          validateAndSelect(e.target.files?.[0])
          e.target.value = ''
        }}
      />

      {!previewUrl ? (
        <div
          role="button"
          tabIndex={0}
          onClick={openPicker}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              openPicker()
            }
          }}
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          className={`group flex min-h-[260px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition-all sm:min-h-[300px] ${
            isDragging
              ? 'border-forest-700 bg-mint-100/80 dark:border-leaf-400 dark:bg-forest-900/40'
              : 'border-[#BDD0C0] bg-mint-50/60 hover:border-leaf-500 hover:bg-mint-50 dark:border-emerald-900/90 dark:bg-[#0e1913] dark:hover:border-leaf-500/70'
          }`}
        >
          <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-white text-forest-800 shadow-sm ring-1 ring-[#DCE7DD] transition-transform duration-200 group-hover:scale-105 dark:bg-[#14251c] dark:text-mint-300 dark:ring-emerald-900">
            <UploadCloud className="h-8 w-8" />
          </div>
          <p className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Drag & drop a plant photograph here
          </p>
          <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-charcoal-500 dark:text-emerald-200/70">
            Capture a clear, well-lit leaf, flower, fruit, or whole plant image (JPEG, PNG, or WEBP ·
            max 10 MB).
          </p>
          <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              leftIcon={<ImagePlus className="h-4 w-4" />}
              onClick={(e) => {
                e.stopPropagation()
                openPicker()
              }}
            >
              Browse Image
            </Button>
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="sm:hidden"
              leftIcon={<Camera className="h-4 w-4" />}
              onClick={(e) => {
                e.stopPropagation()
                openPicker()
              }}
            >
              Take Photo
            </Button>
          </div>
        </div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-[#DCE7DD] bg-white dark:border-emerald-950 dark:bg-[#0e1712]">
          <div className="relative aspect-[4/3] w-full overflow-hidden bg-charcoal-900/5 sm:aspect-[16/11] dark:bg-black/30">
            <img
              src={previewUrl}
              alt={file?.name ?? 'Uploaded plant preview'}
              className="h-full w-full object-contain"
            />
            {isBusy && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-forest-950/45 backdrop-blur-[2px]">
                <div className="pointer-events-none absolute inset-x-0 top-0 h-1 bg-gradient-to-r from-transparent via-mint-300 to-transparent shadow-[0_0_16px_rgba(166,216,172,0.9)] animate-scan-line" />
                <div className="rounded-xl bg-white/95 px-4 py-2.5 text-center shadow-lg dark:bg-[#111c16]/95">
                  <p className="text-sm font-semibold text-forest-900 dark:text-mint-200">
                    Analyzing image…
                  </p>
                  <p className="text-[11px] text-charcoal-500 dark:text-emerald-200/70">
                    Running backend vision model
                  </p>
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#E6EFE7] px-4 py-3 dark:border-emerald-950">
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-charcoal-900 dark:text-white">
                {file?.name}
              </p>
              <p className="text-xs text-charcoal-500 dark:text-emerald-200/65">
                {file ? `${file.type || 'image'} · ${formatFileSize(file.size)}` : ''}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={isBusy}
                leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
                onClick={openPicker}
              >
                Replace
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={isBusy}
                className="text-red-600 hover:bg-red-50 hover:text-red-700 dark:text-red-400 dark:hover:bg-red-950/40"
                leftIcon={<Trash2 className="h-3.5 w-3.5" />}
                onClick={onFileClear}
              >
                Remove
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
