// Curated 32-species catalog from KrishiMitra AI backend (app/ai_models/crop_catalog.json).
// Used for informational display only; disease-detection supported crops are fetched LIVE
// from GET /api/disease/supported-crops.

export interface CatalogCropEntry {
  plantName: string
  scientificName: string
  category: string
}

export const BIOCLIP_CROP_CATALOG: CatalogCropEntry[] = [
  { plantName: 'Rice', scientificName: 'Oryza sativa', category: 'cereal_crop' },
  { plantName: 'Wheat', scientificName: 'Triticum aestivum', category: 'cereal_crop' },
  { plantName: 'Maize', scientificName: 'Zea mays', category: 'cereal_crop' },
  { plantName: 'Sorghum', scientificName: 'Sorghum bicolor', category: 'millet_cereal' },
  { plantName: 'Pearl Millet', scientificName: 'Cenchrus americanus', category: 'millet_cereal' },
  { plantName: 'Tomato', scientificName: 'Solanum lycopersicum', category: 'vegetable_crop' },
  { plantName: 'Potato', scientificName: 'Solanum tuberosum', category: 'tuber_crop' },
  { plantName: 'Chilli', scientificName: 'Capsicum annuum', category: 'spice_vegetable' },
  { plantName: 'Brinjal', scientificName: 'Solanum melongena', category: 'vegetable_crop' },
  { plantName: 'Okra', scientificName: 'Abelmoschus esculentus', category: 'vegetable_crop' },
  { plantName: 'Onion', scientificName: 'Allium cepa', category: 'bulb_vegetable' },
  { plantName: 'Cabbage', scientificName: 'Brassica oleracea var. capitata', category: 'cole_vegetable' },
  { plantName: 'Cauliflower', scientificName: 'Brassica oleracea var. botrytis', category: 'cole_vegetable' },
  { plantName: 'Chickpea', scientificName: 'Cicer arietinum', category: 'pulse_legume' },
  { plantName: 'Pigeon Pea', scientificName: 'Cajanus cajan', category: 'pulse_legume' },
  { plantName: 'Green Gram', scientificName: 'Vigna radiata', category: 'pulse_legume' },
  { plantName: 'Black Gram', scientificName: 'Vigna mungo', category: 'pulse_legume' },
  { plantName: 'Groundnut', scientificName: 'Arachis hypogaea', category: 'oilseed_legume' },
  { plantName: 'Cotton', scientificName: 'Gossypium hirsutum', category: 'fiber_crop' },
  { plantName: 'Sugarcane', scientificName: 'Saccharum officinarum', category: 'cash_crop' },
  { plantName: 'Tobacco', scientificName: 'Nicotiana tabacum', category: 'cash_crop' },
  { plantName: 'Mustard', scientificName: 'Brassica juncea', category: 'oilseed_crop' },
  { plantName: 'Sunflower', scientificName: 'Helianthus annuus', category: 'oilseed_crop' },
  { plantName: 'Mango', scientificName: 'Mangifera indica', category: 'fruit_tree' },
  { plantName: 'Banana', scientificName: 'Musa acuminata', category: 'fruit_crop' },
  { plantName: 'Papaya', scientificName: 'Carica papaya', category: 'fruit_crop' },
  { plantName: 'Guava', scientificName: 'Psidium guajava', category: 'fruit_tree' },
  { plantName: 'Citrus', scientificName: 'Citrus limon', category: 'fruit_tree' },
  { plantName: 'Neem', scientificName: 'Azadirachta indica', category: 'medicinal_tree' },
  { plantName: 'Tulsi', scientificName: 'Ocimum tenuiflorum', category: 'medicinal_herb' },
  { plantName: 'Curry Leaf', scientificName: 'Murraya koenigii', category: 'culinary_tree' },
  { plantName: 'Coconut', scientificName: 'Cocos nucifera', category: 'plantation_palm' },
]

export const CROP_CATEGORY_GROUPS: { key: string; label: string; categories: string[] }[] = [
  { key: 'all', label: 'All Crops (32)', categories: [] },
  { key: 'cereals', label: 'Cereals & Millets', categories: ['cereal_crop', 'millet_cereal'] },
  {
    key: 'vegetables',
    label: 'Vegetables & Spices',
    categories: ['vegetable_crop', 'tuber_crop', 'spice_vegetable', 'bulb_vegetable', 'cole_vegetable'],
  },
  { key: 'pulses', label: 'Pulses & Oilseeds', categories: ['pulse_legume', 'oilseed_legume', 'oilseed_crop'] },
  { key: 'fruits', label: 'Fruits & Trees', categories: ['fruit_tree', 'fruit_crop', 'plantation_palm'] },
  {
    key: 'cash',
    label: 'Commercial & Medicinal',
    categories: ['fiber_crop', 'cash_crop', 'medicinal_tree', 'medicinal_herb', 'culinary_tree'],
  },
]
