import React, { useEffect, useState } from 'react'
import { AnimatePresence } from 'framer-motion'
import { api } from './api'
import Layout from './components/Layout'
import OverviewPage from './pages/OverviewPage'
import LiveRecognitionPage from './pages/LiveRecognitionPage'
import UploadPage from './pages/UploadPage'
import WordReaderPage from './pages/WordReaderPage'
import ModelPerformancePage from './pages/ModelPerformancePage'
import ExplainabilityPage from './pages/ExplainabilityPage'
import HistoryPage from './pages/HistoryPage'
import AboutPage from './pages/AboutPage'

export default function App() {
  const [activePage, setActivePage] = useState('overview')
  const [darkMode, setDarkMode] = useState(() => {
    const saved = localStorage.getItem('glyphvision-theme')
    return saved ? saved === 'dark' : true
  })
  const [health, setHealth] = useState(null)
  const [explainPayload, setExplainPayload] = useState(null)

  useEffect(() => {
    const root = document.documentElement
    if (darkMode) root.classList.add('dark')
    else root.classList.remove('dark')
    localStorage.setItem('glyphvision-theme', darkMode ? 'dark' : 'light')
  }, [darkMode])

  useEffect(() => {
    let mounted = true
    const check = () => {
      api
        .health()
        .then((res) => mounted && setHealth(res))
        .catch(() => mounted && setHealth({ status: 'offline' }))
    }
    check()
    const timer = setInterval(check, 20000)
    return () => {
      mounted = false
      clearInterval(timer)
    }
  }, [])

  const handleInspectExplain = (payload) => {
    setExplainPayload(payload)
    setActivePage('explain')
  }

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return <OverviewPage onNavigate={setActivePage} />
      case 'live':
        return <LiveRecognitionPage onInspectExplain={handleInspectExplain} />
      case 'upload':
        return <UploadPage />
      case 'word':
        return <WordReaderPage />
      case 'performance':
        return <ModelPerformancePage />
      case 'explain':
        return (
          <ExplainabilityPage
            initialPayload={explainPayload}
            onClearPayload={() => setExplainPayload(null)}
          />
        )
      case 'history':
        return <HistoryPage />
      case 'about':
        return <AboutPage />
      default:
        return <OverviewPage onNavigate={setActivePage} />
    }
  }

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      darkMode={darkMode}
      onToggleTheme={() => setDarkMode((v) => !v)}
      health={health}
    >
      <AnimatePresence mode="wait">{renderPage()}</AnimatePresence>
    </Layout>
  )
}
