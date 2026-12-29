import EmergencyPanel from './EmergencyPanel'
import OllamaResult from './OllamaResult'
import QuestionAnswer from './QuestionAnswer'
import SafetyPanel from './SafetyPanel'
import SymptomResults from './SymptomResults'

const VIEWS = {
  emergency: EmergencyPanel,
  safety: SafetyPanel,
  answer: QuestionAnswer,
  ollama: OllamaResult,
  symptom: SymptomResults,
}

// Picks the right component for the server's reply.
function ResultPanel({ result }) {
  if (!result) return null

  const View = VIEWS[result.type]

  return <View data={result.data} />
}

export default ResultPanel