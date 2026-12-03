
import { useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000/api/predict/'

function App() {
  const [symptoms, setSymptoms] = useState('')
  const [predictions, setPredictions] = useState([])
  const [extractedSymptoms, setExtractedSymptoms] = useState([])
  const [disclaimer, setDisclaimer] = useState('')
  const [emergencyMessage, setEmergencyMessage] = useState('')
  const [warningSigns, setWarningSigns] = useState([])
  const [historicalWarningSigns, setHistoricalWarningSigns] = useState([])
  const [resolvedWarningSigns, setResolvedWarningSigns] = useState([])
  const [emergencyDetected, setEmergencyDetected] = useState(false)
  const [safetyReviewRequired, setSafetyReviewRequired] = useState(false)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const analyzeSymptoms = async (event) => {
    event.preventDefault()

    if (!symptoms.trim()) {
      setError('Please describe your symptoms first.')
      return
    }

    // Clear previous results.
    setLoading(true)
    setError('')
    setPredictions([])
    setExtractedSymptoms([])
    setDisclaimer('')
    setEmergencyMessage('')
    setWarningSigns([])
    setHistoricalWarningSigns([])
    setResolvedWarningSigns([])
    setEmergencyDetected(false)
    setSafetyReviewRequired(false)

    try {
      const response = await fetch(API_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          symptoms: symptoms.trim(),
        }),
      })

      const data = await response.json()

      if (Array.isArray(data.extracted_symptoms)) {
        setExtractedSymptoms(data.extracted_symptoms)
      }

      // 1. Handle current emergency FIRST.
      if (data.emergency_detected) {
        setEmergencyDetected(true)
        setEmergencyMessage(
          data.message || 'Potential emergency warning signs detected.'
        )
        setWarningSigns(data.warning_signs || [])
        setDisclaimer(data.disclaimer || '')
        return
      }

      // 2. Handle historical or resolved emergency warnings.
      if (data.safety_review_required) {
        setSafetyReviewRequired(true)
        setEmergencyMessage(
          data.message || 'A historical or resolved serious warning sign was identified.'
        )
        setHistoricalWarningSigns(data.historical_warning_signs || [])
        setResolvedWarningSigns(data.resolved_warning_signs || [])
        setDisclaimer(data.disclaimer || '')
        return
      }

      // 3. Handle unsuccessful API responses.
      if (!response.ok || !data.success) {
        setError(
          data.error || data.detail || 'Unable to analyze symptoms.'
        )
        return
      }

      // 4. Handle normal prediction responses.
      setPredictions(
        Array.isArray(data.predictions) ? data.predictions : []
      )

      setDisclaimer(data.disclaimer || '')

      if (!data.predictions?.length) {
        setError(
          'No predictions were generated. Please describe your symptoms more clearly.'
        )
      }

    } catch (err) {
      console.error('Prediction error:', err)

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
              Understand Your Symptoms.
              <span>Take the Next Step.</span>
            </h1>

            <p>
              Describe how you're feeling and explore preliminary
              AI-generated health insights to help you make more
              informed healthcare decisions.
            </p>

            <a href="#checker" className="primary-button">
              Check Your Symptoms <span>→</span>
            </a>

            <div className="trust-note">
              <span>✓</span>
              Preliminary insights, not a medical diagnosis
            </div>

          </div>

          <div className="hero-visual">
            <div className="medical-card">

              <div className="medical-icon">✚</div>

              <h3>Your health matters.</h3>

              <p>Start by telling us how you feel.</p>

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

        {/* SYMPTOM CHECKER */}
        <section className="checker-section" id="checker">

          <div className="section-heading">
            <span className="eyebrow">SYMPTOM ANALYSIS</span>

            <h2>How are you feeling today?</h2>

            <p>
              Describe the symptoms you're experiencing below.
            </p>
          </div>

          <form className="symptom-card" onSubmit={analyzeSymptoms}>

            <label htmlFor="symptoms">
              Describe your symptoms
            </label>

            <textarea
              id="symptoms"
              value={symptoms}
              onChange={(event) => setSymptoms(event.target.value)}
              placeholder="For example: I have a headache, fever, and muscle pain..."
              rows={5}
              maxLength={5000}
              required
            />

            <div className="input-footer">
              <span>Be as descriptive as possible.</span>
              <span>{symptoms.length}/5000 characters</span>
            </div>

            <button
              type="submit"
              className="primary-button analyze-button"
              disabled={loading || !symptoms.trim()}
            >
              {loading ? 'Analyzing symptoms...' : 'Analyze Symptoms →'}
            </button>

            {loading && (
              <p className="status-message">
                Analyzing your symptoms. Please wait...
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
                            {sign.type.replaceAll('_', ' ')}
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

                {historicalWarningSigns.length > 0 && (
                  <div className="warning-signs">
                    <strong>Historical warning signs:</strong>

                    <ul>
                      {historicalWarningSigns.map((sign, index) => (
                        <li key={`${sign.type}-${index}`}>
                          <strong>
                            {sign.type.replaceAll('_', ' ')}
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
                            {sign.type.replaceAll('_', ' ')}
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

            {/* RECOGNIZED SYMPTOMS */}
            {!emergencyDetected &&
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
            {!emergencyDetected &&
              !safetyReviewRequired &&
              predictions.length > 0 && (
                <div className="results-section">

                  <h3>Preliminary Prediction Results</h3>

                  <p className="results-intro">
                    Conditions suggested by the AI model, ranked by model score:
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
                          <span>{percentage.toFixed(2)}%</span>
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
            for educational purposes only. It does not replace professional
            medical advice, diagnosis, or treatment. Consult a qualified
            healthcare professional about your symptoms. Seek urgent
            medical attention for severe or rapidly worsening symptoms.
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
