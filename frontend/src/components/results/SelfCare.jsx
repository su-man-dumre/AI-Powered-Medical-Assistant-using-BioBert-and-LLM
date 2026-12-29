import { toList } from './toList'

function SelfCare({ selfCare }) {
  if (!selfCare) return null

  return (
    <div className="medical-explanation-section">
      <h3>Self-care and prevention</h3>

      <ul className="result-list">
        {toList(selfCare.care).map((tip) => (
          <li key={tip}>{tip}</li>
        ))}
      </ul>

      <strong>See a doctor if:</strong>

      <ul className="result-list">
        {toList(selfCare.see_doctor).map((reason) => (
          <li key={reason}>{reason}</li>
        ))}
      </ul>

      <p className="results-intro">
        General information adapted from NHS, HSE and nidirect public
        advice. It has not been reviewed by a clinician.
      </p>
    </div>
  )
}

export default SelfCare