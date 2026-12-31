import React, { useEffect, useState } from 'react'
import { Download, Trash2, History as HistoryIcon, RefreshCw } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Card,
  EmptyState,
  ErrorBanner,
  PageTransition,
  SectionHeader,
  SkeletonCard,
} from '../components/UI'

export default function HistoryPage() {
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [modelFilter, setModelFilter] = useState('all')
  const [sourceFilter, setSourceFilter] = useState('all')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const load = async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await api.history({ limit: 150, modelMode: modelFilter, source: sourceFilter })
      setItems(res.items || [])
      setTotal(res.total || 0)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [modelFilter, sourceFilter])

  const handleDelete = async (id) => {
    try {
      await api.deleteHistoryItem(id)
      setItems((prev) => prev.filter((it) => it.id !== id))
      setTotal((t) => Math.max(0, t - 1))
    } catch (e) {
      setError(e.message)
    }
  }

  const handleClear = async () => {
    if (!window.confirm('Clear all logged predictions from SQLite history?')) return
    try {
      await api.clearHistory()
      setItems([])
      setTotal(0)
    } catch (e) {
      setError(e.message)
    }
  }

  const formatModeBadge = (mode) => {
    if (mode === 'digits') return <Badge variant="default">MNIST Digits</Badge>
    if (mode === 'characters') return <Badge variant="cyan">EMNIST Chars</Badge>
    if (mode === 'word_crnn') return <Badge variant="warning">CRNN (Exp.)</Badge>
    return <Badge variant="success">Word Seg.</Badge>
  }

  return (
    <PageTransition>
      <SectionHeader
        title="Prediction History"
        subtitle={`Real inference logs stored in SQLite (${total} total records). Export anytime to CSV.`}
        action={
          <div className="flex flex-wrap items-center gap-2">
            <a
              href={api.exportHistoryUrl()}
              download="prediction_history.csv"
              className="gradient-btn inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold"
            >
              <Download className="h-3.5 w-3.5" /> Export CSV
            </a>
            <button
              onClick={load}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-xs font-medium hover:border-[#7C5CFF]/50"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
            {items.length > 0 && (
              <button
                onClick={handleClear}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#FB7185]/30 px-3 py-2 text-xs font-medium text-[#FB7185] hover:bg-[#FB7185]/10"
              >
                <Trash2 className="h-3.5 w-3.5" /> Clear All
              </button>
            )}
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}

      <Card className="space-y-4">
        <div className="flex flex-wrap items-center gap-3">
          <select
            value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}
            className="rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-xs text-[var(--text)] focus:border-[#7C5CFF] focus:outline-none"
          >
            <option value="all">All Models</option>
            <option value="digits">MNIST Digits</option>
            <option value="characters">EMNIST Characters</option>
            <option value="word_segmentation">Word (Segmented)</option>
            <option value="word_crnn">Word (CRNN Exp.)</option>
          </select>

          <select
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value)}
            className="rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-xs text-[var(--text)] focus:border-[#7C5CFF] focus:outline-none"
          >
            <option value="all">All Sources</option>
            <option value="canvas">Live Canvas</option>
            <option value="upload">Image Upload</option>
          </select>
        </div>

        {loading ? (
          <SkeletonCard height="h-56" />
        ) : items.length === 0 ? (
          <EmptyState
            icon={HistoryIcon}
            title="No predictions logged yet"
            description="Every digit, character, or word you classify on the dashboard will be automatically saved here with timestamps, confidence scores, and previews."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[var(--border)] text-[var(--muted)]">
                <tr>
                  <th className="px-3 py-2.5">Preview</th>
                  <th className="px-3 py-2.5">Prediction</th>
                  <th className="px-3 py-2.5">Model</th>
                  <th className="px-3 py-2.5">Source</th>
                  <th className="px-3 py-2.5 text-right">Confidence</th>
                  <th className="px-3 py-2.5 text-right">Latency</th>
                  <th className="px-3 py-2.5">Time</th>
                  <th className="px-3 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]/60">
                {items.map((item) => (
                  <tr key={item.id} className="hover:bg-[var(--surface-elevated)]/50">
                    <td className="px-3 py-2">
                      {item.preview_data_url ? (
                        <img
                          src={item.preview_data_url}
                          alt={item.predicted_label}
                          className="pixelated h-10 w-10 rounded-lg border border-[var(--border)] bg-black object-contain"
                        />
                      ) : (
                        <span className="text-[var(--muted)]">—</span>
                      )}
                    </td>
                    <td className="font-num px-3 py-2 text-lg font-bold gradient-text">
                      {item.predicted_label}
                    </td>
                    <td className="px-3 py-2">{formatModeBadge(item.model_mode)}</td>
                    <td className="px-3 py-2 capitalize text-[var(--muted)]">{item.source}</td>
                    <td className="font-num px-3 py-2 text-right font-semibold text-[#34D399]">
                      {(item.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="font-num px-3 py-2 text-right text-[var(--muted)]">
                      {item.latency_ms.toFixed(1)} ms
                    </td>
                    <td className="font-num px-3 py-2 text-[var(--muted)]">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-3 py-2 text-right">
                      <button
                        onClick={() => handleDelete(item.id)}
                        className="rounded-lg p-1.5 text-[var(--muted)] transition hover:bg-[#FB7185]/15 hover:text-[#FB7185]"
                        title="Delete entry"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </PageTransition>
  )
}
