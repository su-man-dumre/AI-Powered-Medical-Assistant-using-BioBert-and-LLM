import { toList } from './toList'

function WarningSigns({ signs, title }) {
  const list = toList(signs)

  if (!list.length) return null

  return (
    <div className="warning-signs">
      <strong>{title}</strong>

      <ul>
        {list.map((sign, index) => (
          <li key={`${sign.type}-${index}`}>
            <strong>{(sign.type || 'warning').replaceAll('_', ' ')}</strong>
            {' — '}
            {sign.matched_text}
          </li>
        ))}
      </ul>
    </div>
  )
}

export default WarningSigns