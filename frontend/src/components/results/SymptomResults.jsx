import ExplanationStatus from './ExplanationStatus'
import PredictionList from './PredictionList'
import RecognizedSymptoms from './RecognizedSymptoms'
import SelfCare from './SelfCare'
import TellUsMore from './TellUsMore'
import { toList } from './toList'

// Everything shown after analyzing symptoms.
function SymptomResults({ data }) {
  const predictions = toList(data.predictions)

  return (
    <>
      <RecognizedSymptoms symptoms={data.extracted_symptoms} />

      {predictions.length > 0 && (
        <div className="results-section">
          <PredictionList predictions={predictions} />

          {data.medical_explanation && (
            <div className="medical-explanation-section">
              <h3>Medical Explanation</h3>
              <div className="medical-answer">{data.medical_explanation}</div>
            </div>
          )}

          <TellUsMore questions={data.follow_up_questions} />
          <SelfCare selfCare={data.self_care} />
          <ExplanationStatus status={data.explanation_status} />

          {data.disclaimer && (
            <div className="result-disclaimer">{data.disclaimer}</div>
          )}
        </div>
      )}
    </>
  )
}

export default SymptomResults