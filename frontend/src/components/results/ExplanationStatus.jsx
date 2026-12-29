function ExplanationStatus({ status }) {
  if (status !== 'unavailable') return null

  return (
    <p className="error-message" role="alert">
      The AI explanation is unavailable. Make sure Ollama is running.
    </p>
  )
}

export default ExplanationStatus