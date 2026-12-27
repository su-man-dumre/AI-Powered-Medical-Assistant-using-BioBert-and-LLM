import { useState } from 'react'
import './App.css'
import FollowUpChat from './FollowUpChat'

const API_URL = 'http://127.0.0.1:8000/api/predict/'
const OLLAMA_API_URL = 'http://127.0.0.1:8000/api/ollama-test/'
// Convert backend disease names and internal model labels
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

const getDiseaseDisplayName = (disease) => {
  const name = String(disease || '').trim()

  if (!name) return 'Unknown condition'

  return (
    DISEASE_LABELS[name.toLowerCase()] ||
    name.replace(/model$/i, '').trim() ||
    'Unknown condition'
  )
}

const toList = (value) => (Array.isArray(value) ? value : [])

const App = () => {
  const [mode, setMode] = useState('symptom')
  const [symptoms, setSymptoms] = useState('')

  const [predictions, setPredictions] = useState([])
  const [extractedSymptoms, setExtractedSymptoms] = useState([])

  const [medicalExplanation, setMedicalExplanation] = useState('')
  const [explanationStatus, setExplanationStatus] = useState('')

  const [disclaimer, setDisclaimer] = useState('')
  const [emergencyMessage, setEmergencyMessage] = useState('')

  const [warningSigns, setWarningSigns] = useState([])
  const [historicalWarningSigns, setHistoricalWarningSigns] = useState([])
  const [resolvedWarningSigns, setResolvedWarningSigns] = useState([])

  const [emergencyDetected, setEmergencyDetected] = useState(false)
  const [safetyReviewRequired, setSafetyReviewRequired] = useState(false)
  const [isPastOnly, setIsPastOnly] = useState(false)
  const [crisisDetected, setCrisisDetected] = useState(false)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [ollamaResult, setOllamaResult] = useState(null)
  const [clarifyingQuestions, setClarifyingQuestions] = useState([])
  const [selfCare, setSelfCare] = useState(null)
  const isQuestionMode = mode === 'question'
  const isOllamaMode = mode === 'ollama';
  const clearResults = () => {
    setPredictions([])
    setExtractedSymptoms([])
    setOllamaResult(null);
    setClarifyingQuestions([])
    setSelfCare(null)
    setMedicalExplanation('')
    setExplanationStatus('')

    setDisclaimer('')
    setEmergencyMessage('')

    setWarningSigns([])
    setHistoricalWarningSigns([])
    setResolvedWarningSigns([])

    setEmergencyDetected(false)
    setSafetyReviewRequired(false)
    setIsPastOnly(false)
    setCrisisDetected(false)

    setError('')
  }

  const handleModeChange = (newMode) => {
    if (loading) return

    setMode(newMode)
    clearResults()
  }

    const analyzeSymptoms = async (event) => {
    event.preventDefault()

    const input = symptoms.trim()

    if (!input) {
      setError(
        isQuestionMode
          ? 'Please enter your question first.'
          : 'Please describe your symptoms first.'
      )
      return
    }

    if (loading) return

    setLoading(true)
    clearResults()

    try {
      // Select API endpoint based on current mode
      const endpoint = isOllamaMode
        ? OLLAMA_API_URL
        : API_URL

      // Prepare request payload
      const payload = isOllamaMode
        ? { symptoms: input }
        : isQuestionMode
          ? { mode: 'question', question: input }
          : { mode: 'symptom', symptoms: input }

      // Send API request
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      })

      // Read server response
      const responseText = await response.text()

      let data

      try {
        data = JSON.parse(responseText)
      } catch {
        throw new Error(
          response.ok
            ? 'The server returned an invalid response.'
            : `Server error (${response.status}). Please check Django.`
        )
      }

      // =========================================
      // INDEPENDENT OLLAMA MODE
      // =========================================

      // Safety warnings fall through to the warning panels below.
      if (
        isOllamaMode &&
        !data.emergency_detected &&
        !data.safety_review_required
      ) {
        if (!response.ok || !data.success) {
          setError(
            data.error ||
            data.detail ||
            `Ollama request failed (HTTP ${response.status}).`
          )
          return
        }

        setOllamaResult(data)
        return
      }

      // CURRENT EMERGENCY
      if (data.emergency_detected) {
        setEmergencyDetected(true)
        setCrisisDetected(data.emergency_level === 'crisis')

        setEmergencyMessage(
          data.message || data.summary ||
          'Potential emergency warning signs detected.'
        )

        setWarningSigns(toList(data.warning_signs))
        setHistoricalWarningSigns(toList(data.historical_warning_signs))
        setResolvedWarningSigns(toList(data.resolved_warning_signs))

        setDisclaimer(data.disclaimer || data.limitations || '')
        return
      }

      // SAFETY REVIEW (CURRENT, HISTORICAL OR RESOLVED)
      if (data.safety_review_required) {
        setSafetyReviewRequired(true)

        const historical = toList(data.historical_warning_signs)
        const resolved = toList(data.resolved_warning_signs)
        const pastCount = historical.length + resolved.length

        // Past only when every review sign is historical or resolved.
        setIsPastOnly(
          pastCount > 0 &&
          pastCount === toList(data.safety_review_signs).length
        )

        setEmergencyMessage(
          data.message || data.summary ||
          'A warning sign that needs medical assessment was identified.'
        )

        setWarningSigns(toList(data.warning_signs))
        setHistoricalWarningSigns(historical)
        setResolvedWarningSigns(resolved)

        setDisclaimer(data.disclaimer || '')
        return
      }

      // API ERRORS
      if (!response.ok || !data.success) {
        setError(
          data.error ||
          data.detail ||
          `Unable to process your request (HTTP ${response.status}).`
        )
        return
      }

      // QUESTION MODE
      if (isQuestionMode) {
        const answer = data.answer || data.medical_explanation || ''

        setMedicalExplanation(answer)
        setExplanationStatus(data.explanation_status || '')
        setDisclaimer(data.disclaimer || '')

        if (!answer) {
          setError('No answer was generated. Please try another question.')
        }

        return
      }

      // SYMPTOM MODE
      setExtractedSymptoms(toList(data.extracted_symptoms))

      const predictionResults = toList(data.predictions)

      setPredictions(predictionResults)
      setClarifyingQuestions(toList(data.follow_up_questions))
      setSelfCare(data.self_care || null)
      setMedicalExplanation(data.medical_explanation || '')
      setExplanationStatus(data.explanation_status || '')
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
          'Unable to connect to the server. Make sure the Django backend is running.'
        )
      } else {
        setError(err.message || 'Something went wrong. Please try again.')
      }

    } finally {
      setLoading(false)
    }
  }

  // EXPLANATION STATUS
  const renderExplanationStatus = () => {
    if (explanationStatus !== 'unavailable') return null

    return (
      <p className="error-message" role="alert">
        The AI explanation is unavailable. Make sure Ollama is running.
      </p>
    )
  }

  // WARNING SIGN DISPLAY
  const renderWarningSigns = (signs, title) => {
    if (!signs.length) return null

    return (
      <div className="warning-signs">
        <strong>{title}</strong>

        <ul>
          {signs.map((sign, index) => (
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

        {/* HERO */}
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
              and understand medical information in simple
              language.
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

        {/* MAIN CHECKER */}
        <section className="checker-section" id="checker">
          <div className="section-heading">
            <span className="eyebrow">
              HEALTH INFORMATION ASSISTANT
            </span>

            <h2>What would you like to know?</h2>

            <p>
              Analyze symptoms or ask a question about health.
            </p>
          </div>

          <form className="symptom-card" onSubmit={analyzeSymptoms}>

            
{/* MODE SELECTOR */}
<div className="mode-selector">

  {/* SYMPTOM ANALYSIS */}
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

  {/* ASK A QUESTION */}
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

  {/* OLLAMA AI EXPLANATION */}
  <button
    type="button"
    className={`mode-button ${
      mode === 'ollama' ? 'active' : ''
    }`}
    onClick={() => handleModeChange('ollama')}
    disabled={loading}
    aria-pressed={mode === 'ollama'}
  >
    <span>✦</span>
    Ollama AI Explanation
  </button>

</div>


            {/* INPUT */}
           <label htmlFor="symptoms">
  {isQuestionMode
    ? 'Enter your question'
    : isOllamaMode
      ? 'Enter symptoms for Ollama explanation'
      : 'Describe your symptoms'}
</label>

            <textarea
              id="symptoms"
              value={symptoms}
              onChange={(event) => {
                setSymptoms(event.target.value)
                if (error) setError('')
              }}
             placeholder={
  isQuestionMode
    ? 'For example: What are the common causes of fever and headache?'
    : isOllamaMode
      ? 'For example: I have fever, headache, and body pain...'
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
      : isOllamaMode
        ? 'Describe the symptoms you want Ollama to explain.'
        : 'Be as descriptive as possible.'}
  </span>

  <span>{symptoms.length}/5000 characters</span>
</div>

            {/* SUBMIT */}
            <button
              type="submit"
              className="primary-button analyze-button"
              disabled={loading || !symptoms.trim()}
            >
              {loading
  ? isOllamaMode
    ? 'Generating explanation...'
    : isQuestionMode
      ? 'Finding your answer...'
      : 'Analyzing symptoms...'
  : isOllamaMode
    ? 'Generate AI Explanation →'
    : isQuestionMode
      ? 'Get Answer →'
      : 'Analyze Symptoms →'}
            </button>

            {loading && (
              <p className="status-message" role="status">
                {isOllamaMode
  ? 'Ollama is generating your explanation using the local AI model. Please wait...'
  : isQuestionMode
    ? 'Generating your answer. Please wait...'
    : 'Analyzing your symptoms. Please wait...'}
              </p>
            )}

            {/* ERROR */}
            {error && (
              <p className="error-message" role="alert">
                {error}
              </p>
            )}

            {/* CURRENT EMERGENCY */}
            {emergencyDetected && (
              <div className="emergency-panel" role="alert">
                <div className="emergency-heading">
                  <span className="emergency-icon">⚠</span>

                  <div>
                    <span className="emergency-label">
                      {crisisDetected ? 'SUPPORT IS AVAILABLE' : 'URGENT MEDICAL WARNING'}
                    </span>

                    <h3>
                      {crisisDetected
                        ? 'Please talk to someone now'
                        : 'Potential Emergency Detected'}
                    </h3>
                  </div>
                </div>

                <p>{emergencyMessage}</p>

                {!crisisDetected && (
                  <>
                    {renderWarningSigns(warningSigns, 'Detected warning signs:')}

                    <div className="emergency-action-note">
                      Do not rely on an AI prediction or wait for further
                      analysis. Seek emergency medical care immediately
                      or contact local emergency services.
                    </div>
                  </>
                )}

                {disclaimer && (
                  <p className="emergency-disclaimer">
                    {disclaimer}
                  </p>
                )}
              </div>
            )}

            {/* SAFETY REVIEW */}
            {safetyReviewRequired && (
              <div className="safety-review-panel" role="alert">
                <div className="safety-review-heading">
                  <span className="safety-review-icon">⚠</span>

                  <div>
                    <span className="safety-review-label">
                      MEDICAL SAFETY REVIEW
                    </span>

                    <h3>
                      {isPastOnly
                        ? 'Previous Serious Warning Sign Identified'
                        : 'Seek Medical Assessment Promptly'}
                    </h3>
                  </div>
                </div>

                <p>{emergencyMessage}</p>

                {renderWarningSigns(warningSigns, 'Detected warning signs:')}

                {renderWarningSigns(
                  historicalWarningSigns,
                  'Historical warning signs:'
                )}

                {renderWarningSigns(
                  resolvedWarningSigns,
                  'Resolved warning signs:'
                )}

                {isPastOnly && (
                  <div className="safety-review-action">
                    A past or resolved warning sign does not establish
                    that your condition is medically safe. Consider prompt
                    assessment by a qualified healthcare professional.
                    If symptoms are occurring now or return, seek emergency
                    medical care immediately.
                  </div>
                )}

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

                  {renderExplanationStatus()}

                  {disclaimer && (
                    <div className="result-disclaimer">
                      {disclaimer}
                    </div>
                  )}
                </div>
              )}

            {/* QUESTION MODE STATUS */}
            {!emergencyDetected &&
              !safetyReviewRequired &&
              isQuestionMode &&
              !medicalExplanation &&
              explanationStatus && (
                <div className="results-section">
                  {renderExplanationStatus()}
                </div>
              )}
{/* =========================================
    OLLAMA AI RESULTS
========================================= */}

{isOllamaMode && ollamaResult && (
  <div className="results-section ollama-results">

    <div className="ollama-result-header">
      <div>
        <span className="ollama-label">
          LOCAL AI MODEL
        </span>

        <h3>AI-Generated Explanation</h3>
      </div>

      <span className="ollama-model">
        {ollamaResult.model || 'Ollama'}
      </span>
    </div>

    {/* SUMMARY */}
    <div className="ollama-result-card">
      <h4>Summary</h4>

      <p>
        {ollamaResult.summary ||
          'No summary was generated.'}
      </p>
    </div>

    {/* GENERAL INFORMATION */}
    <div className="ollama-result-card">
      <h4>General Information</h4>

      <p>
        {ollamaResult.general_information ||
          'No general information was generated.'}
      </p>
    </div>

    {/* IMPORTANT LIMITATIONS */}
    <div className="result-disclaimer">
      <strong>Important Limitations</strong>

      <p>
        {ollamaResult.limitations ||
          'This AI-generated information is not a medical diagnosis.'}
      </p>
    </div>

    <p className="ollama-footer-note">
      Generated locally using {ollamaResult.model || 'Ollama'}.
      This output is experimental and has not been clinically validated.
    </p>

  </div>
)}
            {/* RECOGNIZED SYMPTOMS */}
            {!isQuestionMode &&
  !isOllamaMode &&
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

            {/* SYMPTOM MODE RESULTS */}
           {!isQuestionMode &&
  !isOllamaMode &&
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

                    const diseaseName = getDiseaseDisplayName(
                      prediction.disease
                    )

                    return (
                      <div
                        className="prediction-item"
                        key={prediction.label_id ?? index}
                      >
                        <div className="prediction-heading">
                          <strong className="prediction-disease">
                            {diseaseName}
                          </strong>

                          <span className="prediction-score">
                            Model score: {percentage.toFixed(2)}%
                          </span>
                        </div>

                        <div
                          className="score-track"
                          role="progressbar"
                          aria-label={`${diseaseName} model score`}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={Number(percentage.toFixed(2))}
                        >
                          <div
                            className="score-fill"
                            style={{ width: `${percentage}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}

                  <p className="score-note">
                    These percentages represent the model's relative
                    softmax scores for the entered symptoms. They are
                    not calibrated probabilities or confirmed
                    likelihoods of having these conditions. They must
                    not be interpreted as a medical diagnosis.
                  </p>

                  {medicalExplanation && (
                    <div className="medical-explanation-section">
                      <h3>Medical Explanation</h3>

                      <div className="medical-answer">
                        {medicalExplanation}
                      </div>
                    </div>
                  )}

                  {clarifyingQuestions.length > 0 && (
                    <div className="medical-explanation-section">
                      <h3>Tell us more</h3>

                      <ul style={{ paddingLeft: '20px', lineHeight: 1.9 }}>
                        {clarifyingQuestions.map((question) => (
                          <li key={question}>{question}</li>
                        ))}
                      </ul>

                      <p className="results-intro">
                        Add your answers to the description above as full
                        sentences, then click Analyze Symptoms again.
                      </p>
                    </div>
                  )}

                  {selfCare && (
                    <div className="medical-explanation-section">
                      <h3>Self-care and prevention</h3>

                      <ul style={{ paddingLeft: '20px', lineHeight: 1.9 }}>
                        {toList(selfCare.care).map((tip) => (
                          <li key={tip}>{tip}</li>
                        ))}
                      </ul>

                      <strong>See a doctor if:</strong>

                      <ul style={{ paddingLeft: '20px', lineHeight: 1.9 }}>
                        {toList(selfCare.see_doctor).map((reason) => (
                          <li key={reason}>{reason}</li>
                        ))}
                      </ul>

                      <p className="results-intro">
                        General information adapted from NHS, HSE and nidirect
                        public advice. It has not been reviewed by a clinician.
                      </p>
                    </div>
                  )}

                  {renderExplanationStatus()}

                  {disclaimer && (
                    <div className="result-disclaimer">
                      {disclaimer}
                    </div>
                  )}
                </div>
              )}

          </form>

          {/* Outside the form, so Enter does not analyze again. */}
          {mode === 'symptom' &&
            !emergencyDetected &&
            !safetyReviewRequired &&
            predictions.length > 0 && (
              <FollowUpChat
                apiUrl={API_URL}
                symptoms={symptoms.trim()}
                conditions={predictions.slice(0, 3).map((item) => item.disease)}
              />
            )}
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