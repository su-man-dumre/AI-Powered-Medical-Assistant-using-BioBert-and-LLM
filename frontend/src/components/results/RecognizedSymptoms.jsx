import { toList } from './toList'

function RecognizedSymptoms({ symptoms }) {
  const list = toList(symptoms)

  if (!list.length) return null

  return (
    <div className="extracted-section">
      <h3>Recognized Symptoms</h3>

      <div className="symptom-tags">
        {list.map((item, index) => (
          <span className="symptom-tag" key={`${item.symptom}-${index}`}>
            {item.symptom} ({item.status})
          </span>
        ))}
      </div>
    </div>
  )
}

export default RecognizedSymptoms