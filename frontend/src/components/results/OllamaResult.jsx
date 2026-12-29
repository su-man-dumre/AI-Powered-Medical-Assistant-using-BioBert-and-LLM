function OllamaResult({ data }) {
  const model = data.model || 'Ollama'

  return (
    <div className="results-section ollama-results">
      <div className="ollama-result-header">
        <div>
          <span className="ollama-label">LOCAL AI MODEL</span>
          <h3>AI-Generated Explanation</h3>
        </div>

        <span className="ollama-model">{model}</span>
      </div>

      <div className="ollama-result-card">
        <h4>Summary</h4>
        <p>{data.summary || 'No summary was generated.'}</p>
      </div>

      <div className="ollama-result-card">
        <h4>General Information</h4>
        <p>{data.general_information || 'No general information was generated.'}</p>
      </div>

      <div className="result-disclaimer">
        <strong>Important Limitations</strong>
        <p>
          {data.limitations ||
            'This AI-generated information is not a medical diagnosis.'}
        </p>
      </div>

      <p className="ollama-footer-note">
        Generated locally using {model}. This output is experimental and has
        not been clinically validated.
      </p>
    </div>
  )
}

export default OllamaResult