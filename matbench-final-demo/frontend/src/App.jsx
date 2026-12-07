import { useEffect, useState } from 'react'
import { getHealth, getProperties } from './api.js'
import Predict from './pages/Predict.jsx'
import Compare from './pages/Compare.jsx'
import History from './pages/History.jsx'
import Dataset from './pages/Dataset.jsx'

const PAGES = ['Predict & Inspect', 'Compare Models', 'Dataset Explorer', 'History']

export default function App() {
  const [page, setPage] = useState('Predict & Inspect')
  const [menuOpen, setMenuOpen] = useState(false)
  const [properties, setProperties] = useState([])
  const [health, setHealth] = useState(null)
  const [error, setError] = useState('')
  const [prefillFormula, setPrefillFormula] = useState('GaAs')
  const [prefillProperty, setPrefillProperty] = useState('band_gap')

  useEffect(() => {
    Promise.all([getProperties(), getHealth().catch(() => null)])
      .then(([props, h]) => {
        setProperties(props)
        setHealth(h)
      })
      .catch((e) => setError(e.message))
  }, [])

  function openPredictWith(formula, property) {
    setPrefillFormula(formula)
    setPrefillProperty(property)
    setPage('Predict & Inspect')
  }

  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <div className="brand">
            <strong>MatBench LLM Benchmark</strong>
            <span>Materials Property Prediction across LLMs, CrabNet &amp; Classical ML</span>
          </div>
          <button
            type="button"
            className="nav-toggle"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((o) => !o)}
          >
            Menu
          </button>
          <nav className={`site-nav ${menuOpen ? 'open' : ''}`}>
            {PAGES.map((name) => (
              <button
                key={name}
                type="button"
                className={name === page ? 'on' : ''}
                onClick={() => {
                  setPage(name)
                  setMenuOpen(false)
                }}
              >
                {name}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main>
        {error && <p className="error">{error}</p>}
        {properties.length > 0 && page === 'Predict & Inspect' && (
          <Predict
            properties={properties}
            hasHfLlms={Boolean(health?.has_hf_llms)}
            initialFormula={prefillFormula}
            initialProperty={prefillProperty}
          />
        )}
        {properties.length > 0 && page === 'Compare Models' && (
          <Compare properties={properties} />
        )}
        {properties.length > 0 && page === 'Dataset Explorer' && (
          <Dataset properties={properties} onInspectMaterial={openPredictWith} />
        )}
        {properties.length > 0 && page === 'History' && (
          <History properties={properties} onInspectMaterial={openPredictWith} />
        )}
      </main>
    </>
  )
}
