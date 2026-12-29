function Hero() {
  return (
    <section className="hero-section">
      <div className="hero-content">
        <span className="eyebrow">AI-POWERED HEALTHCARE ASSISTANT</span>

        <h1>
          Understand Your Health.
          <span>Find Clear Answers.</span>
        </h1>

        <p>
          Explore preliminary AI-generated health insights,
          and understand medical information in simple language.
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

        <div className="floating-badge">✦ AI-assisted insights</div>
      </div>
    </section>
  )
}

export default Hero