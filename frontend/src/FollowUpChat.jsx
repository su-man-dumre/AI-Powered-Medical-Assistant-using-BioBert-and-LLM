import { useState } from 'react'
import './FollowUpChat.css'

function FollowUpChat({ apiUrl, symptoms, conditions }) {
  // Keep the text that was analyzed, even if the input box is edited.
  const [context] = useState(symptoms)
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState([])
  const [sending, setSending] = useState(false)

  const ask = async () => {
    const text = question.trim()
    if (!text || sending) return

    setSending(true)

    let reply

    try {
      const response = await fetch(apiUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: 'question',
          question: text,
          context_symptoms: context,
          context_conditions: conditions,
          history: turns
            .filter((turn) => turn.fromModel)
            .map((turn) => ({ question: turn.question, answer: turn.answer })),
        }),
      })

      const data = await response.json()

      if (data.emergency_detected || data.safety_review_required) {
        reply = {
          answer: data.message,
          note: data.disclaimer,
          warning: true,
        }
      } else if (data.success && data.answer) {
        reply = { answer: data.answer, fromModel: true }
      } else {
        reply = {
          answer: data.error ||
            'No answer was generated. Make sure Ollama is running.',
        }
      }
    } catch {
      reply = { answer: 'Unable to reach the server. Please try again.' }
    }

    setTurns((earlier) => [...earlier, { question: text, ...reply }])
    setQuestion('')
    setSending(false)
  }

  const handleKeyDown = (event) => {
    if (event.key === 'Enter') {
      event.preventDefault()
      ask()
    }
  }

  return (
    <div className="follow-up">
      <h3>Ask a follow-up question</h3>

      <div aria-live="polite">
        {turns.map((turn, index) => (
          <div key={index}>
            <p className="follow-up-question">{turn.question}</p>
            <div
              className={
                turn.warning ? 'follow-up-answer warning' : 'follow-up-answer'
              }
              role={turn.warning ? 'alert' : undefined}
            >
              <p>{turn.answer}</p>
              {turn.note && <p><small>{turn.note}</small></p>}
            </div>
          </div>
        ))}
      </div>

      <div className="follow-up-row">
        <input
          type="text"
          value={question}
          maxLength={500}
          placeholder="For example: What is this condition?"
          aria-label="Follow-up question"
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button type="button" onClick={ask} disabled={sending}>
          {sending ? 'Answering...' : 'Ask'}
        </button>
      </div>

      <p className="follow-up-note">
        Answers come from a local AI model and may be wrong. They are not a
        diagnosis or medical advice.
      </p>
    </div>
  )
}

export default FollowUpChat