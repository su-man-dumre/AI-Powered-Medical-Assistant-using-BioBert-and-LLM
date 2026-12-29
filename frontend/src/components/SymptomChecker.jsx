import { useState } from 'react'
import { apiFetch } from '../api'
import FollowUpChat from './FollowUpChat'
import InputBox from './InputBox'
import ModeSelector from './ModeSelector'
import ResultPanel from './results/ResultPanel'
import { toList } from './results/toList'

// Sends the text to the server and returns what should be shown:
// { result: { type, data }, error }
const sendRequest = async (mode, text) => {
  const path = mode === 'ollama' ? 'ollama-test/' : 'predict/'
  const body = {
    symptom: { mode: 'symptom', symptoms: text },
    question: { mode: 'question', question: text },
    ollama: { symptoms: text },
  }[mode]

  const response = await apiFetch(path, { method: 'POST', body })

  let data

  try {
    data = await response.json()
  } catch {
    return {
      error: response.ok
        ? 'The server returned an invalid response.'
        : `Server error (${response.status}). Please check Django.`,
    }
  }

  // Safety warnings are checked first, in every mode.
  if (data.emergency_detected) return { result: { type: 'emergency', data } }
  if (data.safety_review_required) return { result: { type: 'safety', data } }

  if (!response.ok || !data.success) {
    return {
      error: data.error || data.detail ||
        `Unable to process your request (HTTP ${response.status}).`,
    }
  }

  if (mode === 'ollama') return { result: { type: 'ollama', data } }

  if (mode === 'question') {
    const answered = data.answer || data.medical_explanation

    return {
      result: { type: 'answer', data },
      error: answered ? '' : 'No answer was generated. Please try another question.',
    }
  }

  return {
    result: { type: 'symptom', data },
    error: toList(data.predictions).length
      ? ''
      : 'No predictions were generated. Please describe your symptoms more clearly.',
  }
}

function SymptomChecker() {
  const [mode, setMode] = useState('symptom')
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const changeMode = (newMode) => {
    if (loading) return

    setMode(newMode)
    setResult(null)
    setError('')
  }

  const changeText = (value) => {
    setText(value)
    if (error) setError('')
  }

  const submit = async (event) => {
    event.preventDefault()

    const input = text.trim()

    if (!input) {
      setError(
        mode === 'question'
          ? 'Please enter your question first.'
          : 'Please describe your symptoms first.'
      )
      return
    }

    if (loading) return

    setLoading(true)
    setResult(null)
    setError('')

    try {
      const reply = await sendRequest(mode, input)

      setResult(reply.result || null)
      setError(reply.error || '')
    } catch (err) {
      console.error('Request error:', err)
      setError(
        'Unable to connect to the server. Make sure the Django backend is running.'
      )
    } finally {
      setLoading(false)
    }
  }

  const predictions =
    result?.type === 'symptom' ? toList(result.data.predictions) : []

  return (
    <section className="checker-section" id="checker">
      <div className="section-heading">
        <span className="eyebrow">HEALTH INFORMATION ASSISTANT</span>

        <h2>What would you like to know?</h2>

        <p>Analyze symptoms or ask a question about health.</p>
      </div>

      <form className="symptom-card" onSubmit={submit}>
        <ModeSelector mode={mode} disabled={loading} onChange={changeMode} />

        <InputBox mode={mode} value={text} loading={loading} onChange={changeText} />

        {error && <p className="error-message" role="alert">{error}</p>}

        <ResultPanel result={result} />
      </form>

      {/* Outside the form, so Enter does not analyze again. */}
      {predictions.length > 0 && (
        <FollowUpChat
          symptoms={text.trim()}
          conditions={predictions.slice(0, 3).map((item) => item.disease)}
        />
      )}
    </section>
  )
}

export default SymptomChecker