import { getDiseaseDisplayName } from './diseaseName'

function PredictionList({ predictions }) {
  return (
    <>
      <h3>Preliminary Prediction Results</h3>

      <p className="results-intro">
        Conditions suggested by the AI model, ranked by model score:
      </p>

      {predictions.map((prediction, index) => {
        const score = Number(prediction.score) || 0
        const percentage = Math.max(0, Math.min(score * 100, 100))
        const name = getDiseaseDisplayName(prediction.disease)

        return (
          <div className="prediction-item" key={prediction.label_id ?? index}>
            <div className="prediction-heading">
              <strong className="prediction-disease">{name}</strong>

              <span className="prediction-score">
                Model score: {percentage.toFixed(2)}%
              </span>
            </div>

            <div
              className="score-track"
              role="progressbar"
              aria-label={`${name} model score`}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Number(percentage.toFixed(2))}
            >
              <div className="score-fill" style={{ width: `${percentage}%` }} />
            </div>
          </div>
        )
      })}

      <p className="score-note">
        These percentages represent the model's relative softmax scores for
        the entered symptoms. They are not calibrated probabilities or
        confirmed likelihoods of having these conditions. They must not be
        interpreted as a medical diagnosis.
      </p>
    </>
  )
}

export default PredictionList