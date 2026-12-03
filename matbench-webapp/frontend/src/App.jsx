import { useEffect, useState } from 'react'
import { getProperties } from './api.js'
import Predict from './pages/Predict.jsx'
import Compare from './pages/Compare.jsx'
import History from './pages/History.jsx'
import Dataset from './pages/Dataset.jsx'

const PAGES = { Predict, 'Compare models': Compare, History, Dataset }

export default function App() {
  const [page, setPage] = useState('Predict')
  const [properties, setProperties] = useState([])
  const [error, setError] = useState('')

  useEffect(() => {
    getProperties().then(setProperties).catch((e) => setError(e.message))
  }, [])

  const Page = PAGES[page]
  return (
    <>
      <header>
        <strong>MatBench Lite</strong>
        <span>Resource-efficient materials property prediction</span>
        <nav>
          {Object.keys(PAGES).map((name) => (
            <button key={name} className={name === page ? 'on' : ''} onClick={() => setPage(name)}>
              {name}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {error && <p className="error">{error}</p>}
        {properties.length > 0 && <Page properties={properties} />}
      </main>
    </>
  )
}
