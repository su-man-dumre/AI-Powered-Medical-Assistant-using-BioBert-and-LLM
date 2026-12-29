import ExplanationStatus from './ExplanationStatus'

function QuestionAnswer({ data }) {
  const answer = data.answer || data.medical_explanation

  if (!answer) {
    return data.explanation_status ? (
      <div className="results-section">
        <ExplanationStatus status={data.explanation_status} />
      </div>
    ) : null
  }

  return (
    <div className="results-section answer-section">
      <h3>Answer</h3>

      <div className="medical-answer">{answer}</div>

      <ExplanationStatus status={data.explanation_status} />

      {data.disclaimer && (
        <div className="result-disclaimer">{data.disclaimer}</div>
      )}
    </div>
  )
}

export default QuestionAnswer