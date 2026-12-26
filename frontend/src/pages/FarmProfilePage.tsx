import { useState, type FormEvent } from 'react'
import {
  CheckCircle2,
  Droplets,
  Layers,
  MapPin,
  Pencil,
  Plus,
  Ruler,
  Trash2,
  X,
} from 'lucide-react'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Input, Select, Textarea } from '../components/ui/Input'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import type { FarmProfile } from '../types/app'
import { BIOCLIP_CROP_CATALOG } from '../utils/cropCatalog'
import { formatDateTime } from '../utils/formatters'

const SOIL_TYPES = [
  'Alluvial Loam',
  'Black Cotton (Vertisol)',
  'Red Sandy Loam',
  'Laterite Soil',
  'Clay Loam',
  'Sandy Soil',
  'Other',
]

const IRRIGATION_TYPES = [
  'Drip & Borewell',
  'Canal Irrigation',
  'Sprinkler',
  'Rainfed',
  'Open Well',
  'Mixed',
]

interface FarmFormState {
  name: string
  location: string
  sizeAcres: string
  soilType: string
  irrigationType: string
  cropsText: string
  notes: string
}

const EMPTY_FORM: FarmFormState = {
  name: '',
  location: '',
  sizeAcres: '2.5',
  soilType: SOIL_TYPES[0],
  irrigationType: IRRIGATION_TYPES[0],
  cropsText: '',
  notes: '',
}

function farmToForm(farm: FarmProfile): FarmFormState {
  return {
    name: farm.name,
    location: farm.location,
    sizeAcres: String(farm.sizeAcres),
    soilType: farm.soilType,
    irrigationType: farm.irrigationType,
    cropsText: farm.crops.join(', '),
    notes: farm.notes,
  }
}

export function FarmProfilePage() {
  const { farms, activeFarmId, setActiveFarmId, addFarm, updateFarm, deleteFarm } = useApp()
  const { showToast } = useToast()

  const [mode, setMode] = useState<'view' | 'create' | 'edit'>('view')
  const [editingId, setEditingId] = useState<string | null>(null)
  const [form, setForm] = useState<FarmFormState>(EMPTY_FORM)
  const [errors, setErrors] = useState<Record<string, string>>({})

  const openCreate = () => {
    setForm(EMPTY_FORM)
    setErrors({})
    setEditingId(null)
    setMode('create')
  }

  const openEdit = (farm: FarmProfile) => {
    setForm(farmToForm(farm))
    setErrors({})
    setEditingId(farm.id)
    setMode('edit')
  }

  const toggleSuggestedCrop = (cropName: string) => {
    const existing = form.cropsText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    const exists = existing.some((c) => c.toLowerCase() === cropName.toLowerCase())
    const next = exists
      ? existing.filter((c) => c.toLowerCase() !== cropName.toLowerCase())
      : [...existing, cropName]
    setForm({ ...form, cropsText: next.join(', ') })
  }

  const handleSave = async (event: FormEvent) => {
    event.preventDefault()
    const nextErrors: Record<string, string> = {}
    if (!form.name.trim()) nextErrors.name = 'Farm name is required.'
    if (!form.location.trim()) nextErrors.location = 'Location is required.'
    const parsedSize = Number(form.sizeAcres)
    if (!Number.isFinite(parsedSize) || parsedSize <= 0) {
      nextErrors.sizeAcres = 'Enter a positive farm size in acres.'
    }
    const crops = form.cropsText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    if (crops.length === 0) {
      nextErrors.cropsText = 'Add at least one cultivated crop.'
    }

    setErrors(nextErrors)
    if (Object.keys(nextErrors).length > 0) return

    const payload = {
      name: form.name.trim(),
      location: form.location.trim(),
      sizeAcres: parsedSize,
      soilType: form.soilType,
      irrigationType: form.irrigationType,
      crops,
      notes: form.notes.trim(),
    }

    if (mode === 'edit' && editingId) {
      await updateFarm(editingId, payload)
      showToast('Farm profile saved to your account.', 'success')
    } else {
      await addFarm(payload)
      showToast('New farm profile saved.', 'success')
    }
    setMode('view')
    setEditingId(null)
  }

  const handleDelete = async (farm: FarmProfile) => {
    await deleteFarm(farm.id)
    if (editingId === farm.id) setMode('view')
    showToast(`Removed “${farm.name}”.`, 'info')
  }

  const selectedCropsLower = new Set(
    form.cropsText
      .split(',')
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean),
  )

  return (
    <div className="space-y-6 animate-fade-up">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 dark:text-white">
            Farm Profiles
          </h2>
          <p className="mt-1 text-sm text-charcoal-500 dark:text-emerald-200/75">
            Manage your farms, soil types, acreage, and cultivated crops synced with your account.
          </p>
        </div>
        {mode === 'view' && (
          <Button leftIcon={<Plus className="h-4 w-4" />} onClick={openCreate}>
            Add Farm
          </Button>
        )}
      </div>

      {/* Create / Edit Form */}
      {mode !== 'view' && (
        <Card className="space-y-5 animate-fade-up">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
              {mode === 'edit' ? 'Edit Farm Profile' : 'Add a New Farm'}
            </h3>
            <button
              type="button"
              onClick={() => setMode('view')}
              className="rounded-lg p-1.5 text-charcoal-500 hover:bg-mint-100 dark:hover:bg-forest-900/50"
              aria-label="Close form"
            >
              <X className="h-5 w-5" />
            </button>
          </div>

          <form onSubmit={(e) => void handleSave(e)} className="space-y-4" noValidate>
            <div className="grid gap-4 sm:grid-cols-2">
              <Input
                id="farm-name"
                label="Farm name"
                placeholder="e.g., Krishna River Plot"
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                error={errors.name}
              />
              <Input
                id="farm-location"
                label="Location (Village, District, State)"
                placeholder="e.g., Tenali, Guntur, Andhra Pradesh"
                value={form.location}
                onChange={(e) => setForm({ ...form, location: e.target.value })}
                error={errors.location}
              />
              <Input
                id="farm-size"
                type="number"
                step="0.1"
                min="0.1"
                label="Farm size (acres)"
                value={form.sizeAcres}
                onChange={(e) => setForm({ ...form, sizeAcres: e.target.value })}
                error={errors.sizeAcres}
              />
              <Select
                id="farm-soil"
                label="Soil type"
                value={form.soilType}
                onChange={(e) => setForm({ ...form, soilType: e.target.value })}
              >
                {SOIL_TYPES.map((soil) => (
                  <option key={soil} value={soil}>
                    {soil}
                  </option>
                ))}
              </Select>
              <Select
                id="farm-irrigation"
                label="Irrigation method"
                value={form.irrigationType}
                onChange={(e) => setForm({ ...form, irrigationType: e.target.value })}
              >
                {IRRIGATION_TYPES.map((method) => (
                  <option key={method} value={method}>
                    {method}
                  </option>
                ))}
              </Select>
              <Input
                id="farm-crops"
                label="Crops cultivated (comma-separated)"
                placeholder="Rice, Tomato, Chilli"
                value={form.cropsText}
                onChange={(e) => setForm({ ...form, cropsText: e.target.value })}
                error={errors.cropsText}
              />
            </div>

            <div className="space-y-1.5">
              <p className="text-xs font-medium text-charcoal-500 dark:text-emerald-200/65">
                Quick-add from catalog:
              </p>
              <div className="flex flex-wrap gap-1.5">
                {BIOCLIP_CROP_CATALOG.slice(0, 14).map((crop) => {
                  const active = selectedCropsLower.has(crop.plantName.toLowerCase())
                  return (
                    <button
                      key={crop.plantName}
                      type="button"
                      onClick={() => toggleSuggestedCrop(crop.plantName)}
                      className={`cursor-pointer rounded-full px-2.5 py-1 text-xs font-medium transition ${
                        active
                          ? 'bg-forest-800 text-white dark:bg-leaf-600'
                          : 'border border-[#D5E2D6] bg-white text-charcoal-700 hover:bg-mint-50 dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-200'
                      }`}
                    >
                      {active ? '✓ ' : '+ '}
                      {crop.plantName}
                    </button>
                  )
                })}
              </div>
            </div>

            <Textarea
              id="farm-notes"
              label="Field notes (optional)"
              placeholder="Seasonal rotation, drainage notes, or recent observations…"
              value={form.notes}
              onChange={(e) => setForm({ ...form, notes: e.target.value })}
            />

            <div className="flex flex-wrap justify-end gap-2.5 pt-2">
              <Button type="button" variant="outline" onClick={() => setMode('view')}>
                Cancel
              </Button>
              <Button type="submit">
                {mode === 'edit' ? 'Save Farm Changes' : 'Save New Farm'}
              </Button>
            </div>
          </form>
        </Card>
      )}

      {farms.length === 0 && mode === 'view' && (
        <Card className="p-8 text-center">
          <p className="text-sm font-semibold text-charcoal-900 dark:text-white">
            No farms added to your account yet
          </p>
          <p className="mt-1 text-xs text-charcoal-500 dark:text-emerald-200/70">
            Add your farm location and crops so live weather and disease checks pre-fill automatically.
          </p>
          <Button className="mt-4" size="sm" leftIcon={<Plus className="h-4 w-4" />} onClick={openCreate}>
            Add Your First Farm
          </Button>
        </Card>
      )}

      {/* Multi-Farm Grid */}
      <div className="grid gap-5 md:grid-cols-2">
        {farms.map((farm) => {
          const isActive = farm.id === activeFarmId
          return (
            <Card
              key={farm.id}
              className={`flex flex-col justify-between gap-4 transition ${
                isActive ? 'ring-2 ring-forest-700/70 dark:ring-leaf-400/70' : ''
              }`}
            >
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="font-display text-lg font-bold text-charcoal-900 dark:text-white">
                        {farm.name}
                      </h3>
                      {isActive && (
                        <Badge variant="green">
                          <CheckCircle2 className="h-3 w-3" />
                          Active
                        </Badge>
                      )}
                    </div>
                    <p className="mt-1 flex items-center gap-1.5 text-xs text-charcoal-500 dark:text-emerald-200/70">
                      <MapPin className="h-3.5 w-3.5 shrink-0" />
                      {farm.location}
                    </p>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => openEdit(farm)}
                      className="rounded-lg p-2 text-charcoal-500 hover:bg-mint-100 hover:text-forest-800 dark:text-emerald-200/70 dark:hover:bg-forest-900/50"
                      aria-label={`Edit ${farm.name}`}
                    >
                      <Pencil className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(farm)}
                      className="rounded-lg p-2 text-charcoal-500 hover:bg-red-50 hover:text-red-600 dark:text-emerald-200/70 dark:hover:bg-red-950/40"
                      aria-label={`Delete ${farm.name}`}
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2 text-xs">
                  <div className="rounded-xl bg-mint-50/80 p-3 dark:bg-[#0e1913]">
                    <div className="flex items-center gap-1 text-charcoal-400">
                      <Ruler className="h-3 w-3" />
                      Size
                    </div>
                    <p className="mt-1 font-bold text-charcoal-900 dark:text-white">
                      {farm.sizeAcres} ac
                    </p>
                  </div>
                  <div className="rounded-xl bg-mint-50/80 p-3 dark:bg-[#0e1913]">
                    <div className="flex items-center gap-1 text-charcoal-400">
                      <Layers className="h-3 w-3" />
                      Soil
                    </div>
                    <p className="mt-1 truncate font-bold text-charcoal-900 dark:text-white">
                      {farm.soilType}
                    </p>
                  </div>
                  <div className="rounded-xl bg-mint-50/80 p-3 dark:bg-[#0e1913]">
                    <div className="flex items-center gap-1 text-charcoal-400">
                      <Droplets className="h-3 w-3" />
                      Water
                    </div>
                    <p className="mt-1 truncate font-bold text-charcoal-900 dark:text-white">
                      {farm.irrigationType}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {farm.crops.map((crop) => (
                    <Badge key={crop} variant="green">
                      {crop}
                    </Badge>
                  ))}
                </div>

                {farm.notes && (
                  <p className="text-xs leading-relaxed text-charcoal-500 dark:text-emerald-200/70">
                    {farm.notes}
                  </p>
                )}
              </div>

              <div className="flex items-center justify-between border-t border-[#E6EFE7] pt-3 text-xs dark:border-emerald-950">
                <span className="text-charcoal-400">
                  Updated {formatDateTime(farm.updatedAt)}
                </span>
                {!isActive && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      setActiveFarmId(farm.id)
                      showToast(`Switched active farm to ${farm.name}.`, 'success')
                    }}
                  >
                    Set Active
                  </Button>
                )}
              </div>
            </Card>
          )
        })}
      </div>
    </div>
  )
}
