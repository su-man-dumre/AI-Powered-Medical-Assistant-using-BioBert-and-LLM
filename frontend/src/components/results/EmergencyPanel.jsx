import WarningSigns from './WarningSigns'

// A current emergency. 'crisis' means self-harm support is needed.
function EmergencyPanel({ data }) {
  const crisis = data.emergency_level === 'crisis'
  const disclaimer = data.disclaimer || data.limitations

  return (
    <div className="emergency-panel" role="alert">
      <div className="emergency-heading">
        <span className="emergency-icon">⚠</span>

        <div>
          <span className="emergency-label">
            {crisis ? 'SUPPORT IS AVAILABLE' : 'URGENT MEDICAL WARNING'}
          </span>

          <h3>
            {crisis ? 'Please talk to someone now' : 'Potential Emergency Detected'}
          </h3>
        </div>
      </div>

      <p>
        {data.message || data.summary ||
          'Potential emergency warning signs detected.'}
      </p>

      {!crisis && (
        <>
          <WarningSigns signs={data.warning_signs} title="Detected warning signs:" />

          <div className="emergency-action-note">
            Do not rely on an AI prediction or wait for further analysis.
            Seek emergency medical care immediately or contact local
            emergency services.
          </div>
        </>
      )}

      {disclaimer && <p className="emergency-disclaimer">{disclaimer}</p>}
    </div>
  )
}

export default EmergencyPanel