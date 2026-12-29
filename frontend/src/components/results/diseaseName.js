// Turn backend disease names and internal model labels
// into user-friendly display names.
const DISEASE_LABELS = {
  flu: 'Influenza (Flu)',
  flumodel: 'Influenza (Flu)',
  influenza: 'Influenza (Flu)',
  influenzamodel: 'Influenza (Flu)',
  dengue: 'Dengue',
  denguemodel: 'Dengue',
  'viral fever': 'Viral Fever',
  'viral fevermodel': 'Viral Fever',
  chikungunya: 'Chikungunya',
  chikungunyamodel: 'Chikungunya',
  malaria: 'Malaria',
  malariamodel: 'Malaria',
}

export const getDiseaseDisplayName = (disease) => {
  const name = String(disease || '').trim()

  if (!name) return 'Unknown condition'

  return (
    DISEASE_LABELS[name.toLowerCase()] ||
    name.replace(/model$/i, '').trim() ||
    'Unknown condition'
  )
}