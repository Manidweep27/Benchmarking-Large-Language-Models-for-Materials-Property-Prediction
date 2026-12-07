export default function Tabs({ properties, value, onChange }) {
  return (
    <p className="tabs">
      {properties.map((p) => (
        <button key={p.key} className={p.key === value ? 'on' : ''} onClick={() => onChange(p.key)}>
          {p.name}
        </button>
      ))}
    </p>
  )
}
