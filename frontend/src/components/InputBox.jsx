// The text for each mode: label, hint, button and loading message.
const TEXT = {
  symptom: {
    label: 'Describe your symptoms',
    placeholder: 'For example: I have a headache, fever, and muscle pain...',
    hint: 'Be as descriptive as possible.',
    button: 'Analyze Symptoms →',
    busy: 'Analyzing symptoms...',
    status: 'Analyzing your symptoms. Please wait...',
  },
  question: {
    label: 'Enter your question',
    placeholder: 'For example: What are the common causes of fever and headache?',
    hint: 'Ask clearly to get a relevant answer.',
    button: 'Get Answer →',
    busy: 'Finding your answer...',
    status: 'Generating your answer. Please wait...',
  },
  ollama: {
    label: 'Enter symptoms for Ollama explanation',
    placeholder: 'For example: I have fever, headache, and body pain...',
    hint: 'Describe the symptoms you want Ollama to explain.',
    button: 'Generate AI Explanation →',
    busy: 'Generating explanation...',
    status:
      'Ollama is generating your explanation using the local AI model. Please wait...',
  },
}

function InputBox({ mode, value, loading, onChange }) {
  const text = TEXT[mode]

  return (
    <>
      <label htmlFor="symptoms">{text.label}</label>

      <textarea
        id="symptoms"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={text.placeholder}
        rows={5}
        maxLength={5000}
        required
      />

      <div className="input-footer">
        <span>{text.hint}</span>
        <span>{value.length}/5000 characters</span>
      </div>

      <button
        type="submit"
        className="primary-button analyze-button"
        disabled={loading || !value.trim()}
      >
        {loading ? text.busy : text.button}
      </button>

      {loading && (
        <p className="status-message" role="status">{text.status}</p>
      )}
    </>
  )
}

export default InputBox