
import { useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000/api/predict/'

function App() {
  const [mode, setMode] = useState('symptom')
  const [symptoms, setSymptoms] = useState('')

  const [predictions, setPredictions] = useState([])
  const [extractedSymptoms, setExtractedSymptoms] = useState([])

  const [medicalExplanation, setMedicalExplanation] = useState('')
  const [medicalSources, setMedicalSources] = useState([])
  const [ragStatus, setRagStatus] = useState('')

  const [disclaimer, setDisclaimer] = useState('')
  const [emergencyMessage, setEmergencyMessage] = useState('')

  const [warningSigns, setWarningSigns] = useState([])
  const [historicalWarningSigns, setHistoricalWarningSigns] = useState([])
  const [resolvedWarningSigns, setResolvedWarningSigns] = useState([])

  const [emergencyDetected, setEmergencyDetected] = useState(false)
  const [safetyReviewRequired, setSafetyReviewRequired] = useState(false)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const isQuestionMode = mode === 'question'

  const clearResults = () => {
    setPredictions([])
    setExtractedSymptoms([])

    setMedicalExplanation('')
    setMedicalSources([])
    setRagStatus('')

    setDisclaimer('')
    setEmergencyMessage('')

    setWarningSigns([])
    setHistoricalWarningSigns([])
    setResolvedWarningSigns([])

    setEmergencyDetected(false)
    setSafetyReviewRequired(false)

    setError('')
  }

  const handleModeChange = (newMode) => {
    if (loading) return

    setMode(newMode)
    clearResults()
  }

  const analyzeSymptoms = async (event) => {
    event.preventDefault()

    if (!symptoms.trim()) {
      setError(
        isQuestionMode
          ? 'Please enter your question first.'
          : 'Please describe your symptoms first.'
      )
      return
    }

    setLoading(true)
    clearResults()

    try {
      const response = await fetch(API_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          mode,
          symptoms: symptoms.trim(),
        }),
      })

      const data = await response.json()

      // --------------------------------------------------
      // 1. HANDLE CURRENT EMERGENCY
      // --------------------------------------------------

      if (data.emergency_detected) {
        setEmergencyDetected(true)

        setEmergencyMessage(
          data.message || 'Potential emergency warning signs detected.'
        )

        setWarningSigns(data.warning_signs || [])

        setHistoricalWarningSigns(
          data.historical_warning_signs || []
        )

        setResolvedWarningSigns(
          data.resolved_warning_signs || []
        )

        setDisclaimer(data.disclaimer || '')
        return
      }

      // --------------------------------------------------
      // 2. HANDLE SAFETY REVIEW
      // --------------------------------------------------

      if (data.safety_review_required) {
        setSafetyReviewRequired(true)

        setEmergencyMessage(
          data.message ||
          'A historical or resolved serious warning sign was identified.'
        )

        setWarningSigns(data.warning_signs || [])

        setHistoricalWarningSigns(
          data.historical_warning_signs || []
        )

        setResolvedWarningSigns(
          data.resolved_warning_signs || []
        )

        setDisclaimer(data.disclaimer || '')
        return
      }

      // --------------------------------------------------
      // 3. HANDLE API ERRORS
      // --------------------------------------------------

      if (!response.ok || !data.success) {
        setError(
          data.error ||
          data.detail ||
          'Unable to process your request.'
        )
        return
      }

      // --------------------------------------------------
      // 4. QUESTION MODE RESULTS
      // --------------------------------------------------

      if (isQuestionMode) {
        const answer =
          data.answer ||
          data.medical_explanation ||
          ''

        setMedicalExplanation(answer)

        setMedicalSources(
          Array.isArray(data.medical_sources)
            ? data.medical_sources
            : []
        )

        setRagStatus(data.rag_status || '')
        setDisclaimer(data.disclaimer || '')

        if (!answer) {
          setError(
            'No answer was generated. Please try another question.'
          )
        }

        return
      }

      // --------------------------------------------------
      // 5. SYMPTOM MODE RESULTS
      // --------------------------------------------------

      if (Array.isArray(data.extracted_symptoms)) {
        setExtractedSymptoms(data.extracted_symptoms)
      }

      const predictionResults = Array.isArray(data.predictions)
        ? data.predictions
        : []

      setPredictions(predictionResults)

      setMedicalExplanation(data.medical_explanation || '')

      setMedicalSources(
        Array.isArray(data.medical_sources)
          ? data.medical_sources
          : []
      )

      setRagStatus(data.rag_status || '')

      setDisclaimer(data.disclaimer || '')

      if (!predictionResults.length) {
        setError(
          'No predictions were generated. Please describe your symptoms more clearly.'
        )
      }

    } catch (err) {
      console.error('Request error:', err)

      if (err instanceof TypeError) {
        setError(
          'Unable to connect to the server. Please make sure the Django backend is running.'
        )
      } else {
        setError('Something went wrong. Please try again.')
      }

    } finally {
      setLoading(false)
    }
  }

  // --------------------------------------------------
  // SOURCE DISPLAY
  // --------------------------------------------------

  const renderSources = () => {
    if (!medicalSources.length) return null

    return (
      <div className="sources-section">

        <h3>Reference Sources</h3>

        <div className="sources-list">

          {medicalSources.map((source, index) => (

            <div
              className="source-item"
              key={source.chunk_id || `${source.title}-${index}`}
            >

              <strong>
                {source.title || 'Untitled document'}
              </strong>

              <p>
                {source.source || 'Unknown source'}
              </p>

              {source.filename && (
                <p>
                  Document: {source.filename}
                </p>
              )}

              {source.page_number != null && (
                <p>
                  Page: {source.page_number}
                </p>
              )}

              {source.document_type && (
                <span className="source-type">
                  {source.document_type.replaceAll('_', ' ')}
                </span>
              )}

              {source.url && (
                <p>
                  <a
                    href={source.url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    View original source →
                  </a>
                </p>
              )}

            </div>

          ))}

        </div>

      </div>
    )
  }

  return (
    <div className="app">

      {/* NAVBAR */}

      <header className="navbar">

        <div className="brand">
          <span className="brand-icon">✚</span>

          <span>
            MedExplain<span className="brand-ai">AI</span>
          </span>
        </div>

        <nav>
          <a href="#home">Home</a>
          <a href="#about">About</a>
        </nav>

        <a href="#checker" className="nav-button">
          Get Started
        </a>

      </header>

      <main id="home">

        {/* HERO SECTION */}

        <section className="hero-section">

          <div className="hero-content">

            <span className="eyebrow">
              AI-POWERED HEALTHCARE ASSISTANT
            </span>

            <h1>
              Understand Your Health.
              <span>Find Clear Answers.</span>
            </h1>

            <p>
              Explore preliminary AI-generated health insights,
              understand medical information, and learn from
              relevant reference documents.
            </p>

            <a href="#checker" className="primary-button">
              Get Started <span>→</span>
            </a>

            <div className="trust-note">
              <span>✓</span>
              Educational insights, not a medical diagnosis
            </div>

          </div>

          <div className="hero-visual">

            <div className="medical-card">

              <div className="medical-icon">✚</div>

              <h3>Your health matters.</h3>

              <p>Ask questions and explore health information.</p>

              <div className="visual-line"></div>
              <div className="visual-line short"></div>

              <div className="visual-footer">
                <span>MedExplainAI</span>
                <span>AI Assistant</span>
              </div>

            </div>

            <div className="floating-badge">
              ✦ AI-assisted insights
            </div>

          </div>

        </section>

        {/* MAIN CHECKER SECTION */}

        <section className="checker-section" id="checker">

          <div className="section-heading">

            <span className="eyebrow">
              HEALTH INFORMATION ASSISTANT
            </span>

            <h2>
              What would you like to know?
            </h2>

            <p>
              Analyze symptoms or ask a question about health
              and your available reference documents.
            </p>

          </div>

          <form className="symptom-card" onSubmit={analyzeSymptoms}>

            {/* MODE SELECTOR */}

            <div className="mode-selector">

              <button
                type="button"
                className={`mode-button ${
                  mode === 'symptom' ? 'active' : ''
                }`}
                onClick={() => handleModeChange('symptom')}
                disabled={loading}
                aria-pressed={mode === 'symptom'}
              >
                <span>✚</span>
                Symptom Analysis
              </button>

              <button
                type="button"
                className={`mode-button ${
                  mode === 'question' ? 'active' : ''
                }`}
                onClick={() => handleModeChange('question')}
                disabled={loading}
                aria-pressed={mode === 'question'}
              >
                <span>✦</span>
                Ask a Question
              </button>

            </div>

            {/* INPUT LABEL */}

            <label htmlFor="symptoms">
              {isQuestionMode
                ? 'Enter your question'
                : 'Describe your symptoms'}
            </label>

            {/* TEXT INPUT */}

            <textarea
              id="symptoms"
              value={symptoms}
              onChange={(event) => {
                setSymptoms(event.target.value)

                if (error) setError('')
              }}
              placeholder={
                isQuestionMode
                  ? 'For example: What is the objective of the AI Powered Medical Assistant project?'
                  : 'For example: I have a headache, fever, and muscle pain...'
              }
              rows={5}
              maxLength={5000}
              required
            />

            <div className="input-footer">

              <span>
                {isQuestionMode
                  ? 'Ask clearly to get a relevant answer.'
                  : 'Be as descriptive as possible.'}
              </span>

              <span>
                {symptoms.length}/5000 characters
              </span>

            </div>

            {/* SUBMIT BUTTON */}

            <button
              type="submit"
              className="primary-button analyze-button"
              disabled={loading || !symptoms.trim()}
            >
              {loading
                ? (
                    isQuestionMode
                      ? 'Finding your answer...'
                      : 'Analyzing symptoms...'
                  )
                : (
                    isQuestionMode
                      ? 'Get Answer →'
                      : 'Analyze Symptoms →'
                  )}
            </button>

            {loading && (
              <p className="status-message">
                {isQuestionMode
                  ? 'Searching reference documents and generating your answer. Please wait...'
                  : 'Analyzing your symptoms. Please wait...'}
              </p>
            )}

            {/* ERROR MESSAGE */}

            {error && (
              <p className="error-message" role="alert">
                {error}
              </p>
            )}

            {/* CURRENT EMERGENCY WARNING */}

            {emergencyDetected && (

              <div className="emergency-panel" role="alert">

                <div className="emergency-heading">

                  <span className="emergency-icon">⚠</span>

                  <div>

                    <span className="emergency-label">
                      URGENT MEDICAL WARNING
                    </span>

                    <h3>Potential Emergency Detected</h3>

                  </div>

                </div>

                <p>{emergencyMessage}</p>

                {warningSigns.length > 0 && (

                  <div className="warning-signs">

                    <strong>Detected warning signs:</strong>

                    <ul>
                      {warningSigns.map((sign, index) => (

                        <li key={`${sign.type}-${index}`}>

                          <strong>
                            {(sign.type || 'warning').replaceAll('_', ' ')}
                          </strong>

                          {' — '}

                          {sign.matched_text}

                        </li>

                      ))}
                    </ul>

                  </div>

                )}

                <div className="emergency-action-note">
                  Do not rely on an AI prediction or wait for further
                  analysis. Seek emergency medical care immediately
                  or contact local emergency services.
                </div>

                {disclaimer && (
                  <p className="emergency-disclaimer">
                    {disclaimer}
                  </p>
                )}

              </div>

            )}

            {/* HISTORICAL / RESOLVED SAFETY REVIEW */}

            {safetyReviewRequired && (

              <div className="safety-review-panel" role="alert">

                <div className="safety-review-heading">

                  <span className="safety-review-icon">⚠</span>

                  <div>

                    <span className="safety-review-label">
                      MEDICAL SAFETY REVIEW
                    </span>

                    <h3>Previous Serious Warning Sign Identified</h3>

                  </div>

                </div>

                <p>{emergencyMessage}</p>

                {warningSigns.length > 0 && (

                  <div className="warning-signs">

                    <strong>Detected warning signs:</strong>

                    <ul>
                      {warningSigns.map((sign, index) => (

                        <li key={`${sign.type}-${index}`}>

                          <strong>
                            {(sign.type || 'warning').replaceAll('_', ' ')}
                          </strong>

                          {' — '}

                          {sign.matched_text}

                        </li>

                      ))}
                    </ul>

                  </div>

                )}

                {historicalWarningSigns.length > 0 && (

                  <div className="warning-signs">

                    <strong>Historical warning signs:</strong>

                    <ul>
                      {historicalWarningSigns.map((sign, index) => (

                        <li key={`${sign.type}-${index}`}>

                          <strong>
                            {(sign.type || 'warning').replaceAll('_', ' ')}
                          </strong>

                          {' — '}

                          {sign.matched_text}

                        </li>

                      ))}
                    </ul>

                  </div>

                )}

                {resolvedWarningSigns.length > 0 && (

                  <div className="warning-signs">

                    <strong>Resolved warning signs:</strong>

                    <ul>
                      {resolvedWarningSigns.map((sign, index) => (

                        <li key={`${sign.type}-${index}`}>

                          <strong>
                            {(sign.type || 'warning').replaceAll('_', ' ')}
                          </strong>

                          {' — '}

                          {sign.matched_text}

                        </li>

                      ))}
                    </ul>

                  </div>

                )}

                <div className="safety-review-action">
                  A past or resolved warning sign does not establish
                  that your condition is medically safe. Consider prompt
                  assessment by a qualified healthcare professional.
                  If symptoms are occurring now or return, seek emergency
                  medical care immediately.
                </div>

                {disclaimer && (
                  <p className="emergency-disclaimer">
                    {disclaimer}
                  </p>
                )}

              </div>

            )}

            {/* QUESTION MODE ANSWER */}

            {!emergencyDetected &&
              !safetyReviewRequired &&
              isQuestionMode &&
              medicalExplanation && (

                <div className="results-section answer-section">

                  <h3>Answer</h3>

                  <div className="medical-answer">
                    {medicalExplanation}
                  </div>

                  {ragStatus === 'no_relevant_evidence' && (

                    <p className="status-message">
                      No sufficiently relevant reference material
                      was found in the available knowledge base.
                    </p>

                  )}

                  {ragStatus === 'unavailable' && (

                    <p className="error-message">
                      The reference-answering service is currently
                      unavailable. Please try again.
                    </p>

                  )}

                  {renderSources()}

                  {disclaimer && (
                    <div className="result-disclaimer">
                      {disclaimer}
                    </div>
                  )}

                </div>

              )}

            {/* RECOGNIZED SYMPTOMS */}

            {!isQuestionMode &&
              !emergencyDetected &&
              !safetyReviewRequired &&
              extractedSymptoms.length > 0 && (

                <div className="extracted-section">

                  <h3>Recognized Symptoms</h3>

                  <div className="symptom-tags">

                    {extractedSymptoms.map((item, index) => (

                      <span
                        className="symptom-tag"
                        key={`${item.symptom}-${index}`}
                      >
                        {item.symptom} ({item.status})
                      </span>

                    ))}

                  </div>

                </div>

              )}

            {/* NORMAL PREDICTION RESULTS */}

            {!isQuestionMode &&
              !emergencyDetected &&
              !safetyReviewRequired &&
              predictions.length > 0 && (

                <div className="results-section">

                  <h3>Preliminary Prediction Results</h3>

                  <p className="results-intro">
                    Conditions suggested by the AI model,
                    ranked by model score:
                  </p>

                  {predictions.map((prediction, index) => {

                    const score = Number(prediction.score) || 0

                    const percentage = Math.max(
                      0,
                      Math.min(score * 100, 100)
                    )

                    return (

                      <div
                        className="prediction-item"
                        key={prediction.label_id ?? index}
                      >

                        <div className="prediction-heading">

                          <strong>{prediction.disease}</strong>

                          <span>
                            Model score: {percentage.toFixed(2)}%
                          </span>

                        </div>

                        <div className="score-track">

                          <div
                            className="score-fill"
                            style={{ width: `${percentage}%` }}
                          />

                        </div>

                      </div>

                    )
                  })}

                  <p className="score-note">
                    Scores represent the model's softmax outputs.
                    They are not calibrated probabilities or confirmed
                    likelihoods of disease.
                  </p>

                  {medicalExplanation && (

                    <div className="medical-explanation-section">

                      <h3>Medical Explanation</h3>

                      <div className="medical-answer">
                        {medicalExplanation}
                      </div>

                      {renderSources()}

                    </div>

                  )}

                  {disclaimer && (

                    <div className="result-disclaimer">
                      {disclaimer}
                    </div>

                  )}

                </div>

              )}

          </form>

        </section>

        {/* MEDICAL DISCLAIMER */}

        <section className="disclaimer" id="about">

          <strong>Important medical disclaimer</strong>

          <p>
            MedExplainAI provides preliminary AI-generated information
            for educational purposes only. It does not replace
            professional medical advice, diagnosis, or treatment.
            Consult a qualified healthcare professional about your
            symptoms. Seek urgent medical attention for severe or
            rapidly worsening symptoms.
          </p>

        </section>

      </main>

      {/* FOOTER */}

      <footer>

        <div className="brand">

          <span className="brand-icon">✚</span>

          <span>
            MedExplain<span className="brand-ai">AI</span>
          </span>

        </div>

        <p>
          Built to make healthcare information easier to understand.
        </p>

        <span>© 2026 MedExplainAI</span>

      </footer>

    </div>
  )
}

export default App
