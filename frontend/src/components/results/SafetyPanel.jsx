import WarningSigns from './WarningSigns'
import { toList } from './toList'

// A warning sign that needs medical assessment (current or past).
function SafetyPanel({ data }) {
  const pastCount =
    toList(data.historical_warning_signs).length +
    toList(data.resolved_warning_signs).length

  // Past only when every review sign is historical or resolved.
  const isPastOnly =
    pastCount > 0 && pastCount === toList(data.safety_review_signs).length

  return (
    <div className="safety-review-panel" role="alert">
      <div className="safety-review-heading">
        <span className="safety-review-icon">⚠</span>

        <div>
          <span className="safety-review-label">MEDICAL SAFETY REVIEW</span>

          <h3>
            {isPastOnly
              ? 'Previous Serious Warning Sign Identified'
              : 'Seek Medical Assessment Promptly'}
          </h3>
        </div>
      </div>

      <p>
        {data.message || data.summary ||
          'A warning sign that needs medical assessment was identified.'}
      </p>

      <WarningSigns signs={data.warning_signs} title="Detected warning signs:" />
      <WarningSigns
        signs={data.historical_warning_signs}
        title="Historical warning signs:"
      />
      <WarningSigns
        signs={data.resolved_warning_signs}
        title="Resolved warning signs:"
      />

      {isPastOnly && (
        <div className="safety-review-action">
          A past or resolved warning sign does not establish that your
          condition is medically safe. Consider prompt assessment by a
          qualified healthcare professional. If symptoms are occurring now
          or return, seek emergency medical care immediately.
        </div>
      )}

      {data.disclaimer && (
        <p className="emergency-disclaimer">{data.disclaimer}</p>
      )}
    </div>
  )
}

export default SafetyPanel