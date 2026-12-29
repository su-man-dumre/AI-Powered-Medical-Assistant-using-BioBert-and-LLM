import { toList } from './toList'

function TellUsMore({ questions }) {
  const list = toList(questions)

  if (!list.length) return null

  return (
    <div className="medical-explanation-section">
      <h3>Tell us more</h3>

      <ul className="result-list">
        {list.map((question) => (
          <li key={question}>{question}</li>
        ))}
      </ul>

      <p className="results-intro">
        Add your answers to the description above as full sentences, then
        click Analyze Symptoms again.
      </p>
    </div>
  )
}

export default TellUsMore