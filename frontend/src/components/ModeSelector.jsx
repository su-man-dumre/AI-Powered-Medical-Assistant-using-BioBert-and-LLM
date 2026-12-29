const MODES = [
  { id: 'symptom', icon: '✚', label: 'Symptom Analysis' },
  { id: 'question', icon: '✦', label: 'Ask a Question' },
  { id: 'ollama', icon: '✦', label: 'Ollama AI Explanation' },
]

function ModeSelector({ mode, disabled, onChange }) {
  return (
    <div className="mode-selector">
      {MODES.map((item) => (
        <button
          key={item.id}
          type="button"
          className={`mode-button ${mode === item.id ? 'active' : ''}`}
          onClick={() => onChange(item.id)}
          disabled={disabled}
          aria-pressed={mode === item.id}
        >
          <span>{item.icon}</span>
          {item.label}
        </button>
      ))}
    </div>
  )
}

export default ModeSelector