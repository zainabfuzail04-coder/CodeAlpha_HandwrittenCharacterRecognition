import React, { useEffect, useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  Cell,
} from 'recharts'
import { AlertTriangle, FlaskConical, TrendingUp, Grid3X3, ListOrdered } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Card,
  EmptyState,
  ErrorBanner,
  ModeToggle,
  PageTransition,
  SectionHeader,
  SkeletonCard,
} from '../components/UI'

function InteractiveConfusionMatrix({ matrix, classes, normalized }) {
  const [hoverCell, setHoverCell] = useState(null)

  const rowSums = useMemo(
    () => matrix.map((row) => Math.max(1, row.reduce((a, b) => a + b, 0))),
    [matrix]
  )

  const maxOffDiag = useMemo(() => {
    let m = 1
    for (let i = 0; i < matrix.length; i++) {
      for (let j = 0; j < matrix.length; j++) {
        if (i !== j) {
          const val = normalized ? matrix[i][j] / rowSums[i] : matrix[i][j]
          if (val > m) m = val
        }
      }
    }
    return normalized ? Math.max(0.05, m) : Math.max(1, m)
  }, [matrix, rowSums, normalized])

  const isLarge = classes.length > 15
  const cellSize = isLarge ? 16 : 38

  const getColor = (i, j, val) => {
    if (i === j) {
      const ratio = Math.min(1, val / rowSums[i])
      return `rgba(52, 211, 153, ${0.22 + ratio * 0.72})`
    }
    if (val === 0) return 'rgba(148, 163, 184, 0.04)'
    const norm = normalized ? val / rowSums[i] : val
    const intensity = Math.min(1, Math.pow(norm / maxOffDiag, 0.65))
    return `rgba(251, 113, 133, ${0.18 + intensity * 0.80})`
  }

  return (
    <div className="space-y-3">
      {/* Live Hover Info Strip */}
      <div className="flex min-h-[38px] flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3.5 py-2 text-xs">
        {hoverCell ? (
          <div className="flex flex-wrap items-center gap-3">
            <span>
              True: <strong className="font-num text-[#22D3EE]">{classes[hoverCell.i]}</strong>
            </span>
            <span>
              Predicted: <strong className="font-num text-[#7C5CFF]">{classes[hoverCell.j]}</strong>
            </span>
            <span>
              Count: <strong className="font-num">{hoverCell.count.toLocaleString()}</strong>
            </span>
            <span>
              Row %:{' '}
              <strong
                className={`font-num ${
                  hoverCell.i === hoverCell.j ? 'text-[#34D399]' : 'text-[#FB7185]'
                }`}
              >
                {((hoverCell.count / rowSums[hoverCell.i]) * 100).toFixed(2)}%
              </strong>
            </span>
          </div>
        ) : (
          <span className="text-[var(--muted)]">
            Hover over any cell to inspect exact true vs predicted counts. Diagonal = correct (emerald), off-diagonal = errors (rose).
          </span>
        )}
      </div>

      <div className="overflow-auto rounded-xl border border-[var(--border)] bg-[#0B1020]/40 p-3">
        <div className="inline-block">
          {/* Column headers */}
          <div className="flex" style={{ paddingLeft: isLarge ? 26 : 32 }}>
            {classes.map((c, j) => (
              <div
                key={`col-${j}`}
                className="font-num flex items-center justify-center text-[var(--muted)]"
                style={{ width: cellSize, height: isLarge ? 18 : 24, fontSize: isLarge ? 9 : 11 }}
              >
                {c}
              </div>
            ))}
          </div>

          {/* Rows */}
          {matrix.map((row, i) => (
            <div key={`row-${i}`} className="flex items-center">
              <div
                className="font-num pr-1.5 text-right text-[var(--muted)]"
                style={{ width: isLarge ? 26 : 32, fontSize: isLarge ? 9 : 11 }}
              >
                {classes[i]}
              </div>
              {row.map((val, j) => {
                const isActive = hoverCell?.i === i && hoverCell?.j === j
                return (
                  <div
                    key={`cell-${i}-${j}`}
                    onMouseEnter={() => setHoverCell({ i, j, count: val })}
                    style={{
                      width: cellSize,
                      height: cellSize,
                      backgroundColor: getColor(i, j, val),
                    }}
                    className={`font-num flex cursor-pointer items-center justify-center border border-black/15 transition-transform ${
                      isActive ? 'z-10 scale-110 ring-2 ring-[#22D3EE]' : ''
                    } ${isLarge ? 'text-[0px]' : 'text-[10px] font-medium text-white/95'}`}
                    title={`True ${classes[i]} → Pred ${classes[j]}: ${val}`}
                  >
                    {!isLarge ? (normalized ? `${((val / rowSums[i]) * 100).toFixed(0)}` : val) : ''}
                  </div>
                )
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export default function ModelPerformancePage() {
  const [selectedModel, setSelectedModel] = useState('mnist')
  const [metrics, setMetrics] = useState(null)
  const [crnnMetrics, setCrnnMetrics] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [normalizeCM, setNormalizeCM] = useState(false)
  const [sortBy, setSortBy] = useState('index')

  const load = async (target) => {
    setLoading(true)
    setError(null)
    try {
      if (target === 'crnn') {
        const res = await api.metrics('crnn')
        setCrnnMetrics(res)
      } else {
        const res = await api.metrics(target)
        setMetrics(res)
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load(selectedModel)
  }, [selectedModel])

  const sortedPerClass = useMemo(() => {
    if (!metrics?.per_class) return []
    const arr = [...metrics.per_class]
    if (sortBy === 'acc_asc') arr.sort((a, b) => a.accuracy - b.accuracy)
    else if (sortBy === 'acc_desc') arr.sort((a, b) => b.accuracy - a.accuracy)
    else if (sortBy === 'errors_desc') arr.sort((a, b) => b.errors - a.errors)
    return arr
  }, [metrics, sortBy])

  const chartTooltipStyle = {
    backgroundColor: '#131A2E',
    border: '1px solid #25304D',
    borderRadius: '12px',
    color: '#F1F5F9',
    fontSize: '12px',
  }

  return (
    <PageTransition>
      <SectionHeader
        title="Model Performance"
        subtitle="Real test-set metrics, training curves, interactive confusion matrix, per-class breakdown, and misclassified samples."
        action={
          <ModeToggle
            value={selectedModel}
            onChange={setSelectedModel}
            options={[
              { value: 'mnist', label: 'MNIST (10)' },
              { value: 'emnist', label: 'EMNIST (47)' },
              { value: 'crnn', label: 'CRNN (Exp.)' },
            ]}
          />
        }
      />

      {error && <ErrorBanner message={error} onRetry={() => load(selectedModel)} />}

      {loading ? (
        <div className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[1, 2, 3, 4].map((k) => (
              <SkeletonCard key={k} height="h-24" />
            ))}
          </div>
          <SkeletonCard height="h-72" />
        </div>
      ) : selectedModel === 'crnn' ? (
        crnnMetrics ? (
          <div className="space-y-6">
            <div className="flex items-start gap-3 rounded-2xl border border-[#FBBF24]/40 bg-[#FBBF24]/10 px-4 py-3 text-xs text-[#FBBF24]">
              <FlaskConical className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{crnnMetrics.note}</span>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <Card>
                <p className="text-xs text-[var(--muted)]">Exact Word Accuracy</p>
                <p className="font-num mt-1 text-3xl font-bold text-[#34D399]">
                  {(crnnMetrics.summary.word_accuracy * 100).toFixed(2)}%
                </p>
                <p className="mt-1 text-xs text-[var(--muted)]">
                  {crnnMetrics.summary.exact_matches} / {crnnMetrics.summary.test_words} test words
                </p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--muted)]">Character Error Rate (CER)</p>
                <p className="font-num mt-1 text-3xl font-bold text-[#FBBF24]">
                  {(crnnMetrics.summary.cer * 100).toFixed(2)}%
                </p>
                <p className="mt-1 text-xs text-[var(--muted)]">Levenshtein edit distance / chars</p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--muted)]">Char Accuracy (1 - CER)</p>
                <p className="font-num mt-1 text-3xl font-bold text-[#22D3EE]">
                  {(crnnMetrics.summary.char_accuracy * 100).toFixed(2)}%
                </p>
                <p className="mt-1 text-xs text-[var(--muted)]">Synthetic EMNIST test split</p>
              </Card>
              <Card>
                <p className="text-xs text-[var(--muted)]">Parameters</p>
                <p className="font-num mt-1 text-3xl font-bold text-[#7C5CFF]">
                  {(crnnMetrics.summary.params_total / 1000).toFixed(0)}K
                </p>
                <p className="mt-1 text-xs text-[var(--muted)]">Best epoch #{crnnMetrics.summary.best_epoch}</p>
              </Card>
            </div>

            <Card>
              <h2 className="mb-4 text-sm font-semibold">CTC Loss & Character Error Rate Curve</h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={crnnMetrics.training_history}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="epoch" stroke="#94A3B8" fontSize={11} />
                    <YAxis stroke="#94A3B8" fontSize={11} />
                    <Tooltip contentStyle={chartTooltipStyle} />
                    <Legend />
                    <Line type="monotone" dataKey="train_loss" name="Train CTC Loss" stroke="#7C5CFF" strokeWidth={2.5} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="val_loss" name="Val CTC Loss" stroke="#22D3EE" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <h2 className="mb-4 text-sm font-semibold">Sample Held-Out Synthetic Test Words</h2>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {crnnMetrics.sample_predictions?.map((s, idx) => (
                  <div key={idx} className="card-subtle p-3 space-y-2">
                    <div className="rounded-lg bg-black p-2">
                      <img src={s.image} alt={s.ground_truth} className="mx-auto h-12 object-contain" />
                    </div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-num">
                        GT: <strong className="text-[var(--text)]">{s.ground_truth}</strong>
                      </span>
                      <span className={`font-num font-bold ${s.correct ? 'text-[#34D399]' : 'text-[#FB7185]'}`}>
                        Pred: {s.predicted}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          </div>
        ) : (
          <EmptyState icon={FlaskConical} title="No CRNN metrics available" description="Run the CRNN training script first." />
        )
      ) : metrics ? (
        <div className="space-y-6">
          {/* Summary KPIs */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card>
              <p className="text-xs uppercase tracking-wider text-[var(--muted)]">Test Accuracy</p>
              <p className="font-num mt-1.5 text-3xl font-bold text-[#34D399]">
                {(metrics.summary.accuracy * 100).toFixed(2)}%
              </p>
              <p className="mt-1 text-xs text-[var(--muted)]">
                {metrics.summary.error_samples.toLocaleString()} errors / {metrics.summary.test_samples.toLocaleString()}
              </p>
            </Card>
            <Card>
              <p className="text-xs uppercase tracking-wider text-[var(--muted)]">Macro Precision</p>
              <p className="font-num mt-1.5 text-3xl font-bold text-[#22D3EE]">
                {(metrics.summary.precision_macro * 100).toFixed(2)}%
              </p>
              <p className="mt-1 text-xs text-[var(--muted)]">Weighted: {(metrics.summary.precision_weighted * 100).toFixed(2)}%</p>
            </Card>
            <Card>
              <p className="text-xs uppercase tracking-wider text-[var(--muted)]">Macro Recall</p>
              <p className="font-num mt-1.5 text-3xl font-bold text-[#7C5CFF]">
                {(metrics.summary.recall_macro * 100).toFixed(2)}%
              </p>
              <p className="mt-1 text-xs text-[var(--muted)]">Weighted: {(metrics.summary.recall_weighted * 100).toFixed(2)}%</p>
            </Card>
            <Card>
              <p className="text-xs uppercase tracking-wider text-[var(--muted)]">Macro F1 Score</p>
              <p className="font-num mt-1.5 text-3xl font-bold gradient-text">
                {(metrics.summary.f1_macro * 100).toFixed(2)}%
              </p>
              <p className="mt-1 text-xs text-[var(--muted)]">Best epoch #{metrics.summary.best_epoch} · {metrics.summary.training_seconds.toFixed(0)}s</p>
            </Card>
          </div>

          {/* Training Curves */}
          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold">
                <TrendingUp className="h-4 w-4 text-[#7C5CFF]" /> Accuracy Curve (Train vs Val)
              </h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={metrics.training_history.map((h) => ({
                      ...h,
                      train_acc_pct: Number((h.train_acc * 100).toFixed(2)),
                      val_acc_pct: Number((h.val_acc * 100).toFixed(2)),
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="epoch" stroke="#94A3B8" fontSize={11} />
                    <YAxis domain={['auto', 100]} stroke="#94A3B8" fontSize={11} tickFormatter={(v) => `${v}%`} />
                    <Tooltip contentStyle={chartTooltipStyle} formatter={(v) => `${v}%`} />
                    <Legend />
                    <Line type="monotone" dataKey="train_acc_pct" name="Train Acc" stroke="#7C5CFF" strokeWidth={2.5} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="val_acc_pct" name="Val Acc" stroke="#34D399" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold">
                <TrendingUp className="h-4 w-4 text-[#22D3EE]" /> Loss Curve (Train vs Val)
              </h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={metrics.training_history}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="epoch" stroke="#94A3B8" fontSize={11} />
                    <YAxis stroke="#94A3B8" fontSize={11} />
                    <Tooltip contentStyle={chartTooltipStyle} />
                    <Legend />
                    <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#7C5CFF" strokeWidth={2.5} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#22D3EE" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          {/* Interactive Confusion Matrix */}
          <Card>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="flex items-center gap-2 text-sm font-semibold">
                  <Grid3X3 className="h-4 w-4 text-[#34D399]" /> Interactive Confusion Matrix
                </h2>
                <p className="text-xs text-[var(--muted)]">
                  Rows = ground-truth class, Columns = predicted class ({metrics.num_classes}×{metrics.num_classes})
                </p>
              </div>
              <ModeToggle
                value={normalizeCM ? 'norm' : 'raw'}
                onChange={(v) => setNormalizeCM(v === 'norm')}
                options={[
                  { value: 'raw', label: 'Raw Counts' },
                  { value: 'norm', label: 'Row Normalized' },
                ]}
              />
            </div>
            <InteractiveConfusionMatrix
              matrix={metrics.confusion_matrix}
              classes={metrics.classes}
              normalized={normalizeCM}
            />
          </Card>

          {/* Per-Class Accuracy Chart + Most Confused Pairs */}
          <div className="grid gap-6 lg:grid-cols-12">
            <Card className="lg:col-span-7">
              <h2 className="mb-4 text-sm font-semibold">Per-Class Test Accuracy</h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={metrics.per_class.map((c) => ({
                      label: c.label,
                      acc: Number((c.accuracy * 100).toFixed(2)),
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="label" stroke="#94A3B8" fontSize={metrics.num_classes > 15 ? 9 : 11} interval={0} />
                    <YAxis domain={[metrics.num_classes > 15 ? 40 : 95, 100]} stroke="#94A3B8" fontSize={11} tickFormatter={(v) => `${v}%`} />
                    <Tooltip contentStyle={chartTooltipStyle} formatter={(v) => [`${v}%`, 'Accuracy']} />
                    <Bar dataKey="acc" radius={[4, 4, 0, 0]}>
                      {metrics.per_class.map((c, idx) => (
                        <Cell
                          key={idx}
                          fill={c.accuracy >= 0.95 ? '#34D399' : c.accuracy >= 0.85 ? '#22D3EE' : c.accuracy >= 0.7 ? '#FBBF24' : '#FB7185'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="lg:col-span-5">
              <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold">
                <AlertTriangle className="h-4 w-4 text-[#FB7185]" /> Most Confused Pairs
              </h2>
              <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                {metrics.most_confused_pairs.slice(0, 12).map((p, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-num text-[var(--muted)]">#{i + 1}</span>
                      <span className="font-num rounded bg-[#22D3EE]/15 px-2 py-0.5 font-bold text-[#22D3EE]">
                        {p.true_label}
                      </span>
                      <span className="text-[var(--muted)]">→</span>
                      <span className="font-num rounded bg-[#FB7185]/15 px-2 py-0.5 font-bold text-[#FB7185]">
                        {p.pred_label}
                      </span>
                    </div>
                    <div className="font-num text-right">
                      <span className="font-semibold">{p.count}</span>
                      <span className="ml-1.5 text-[var(--muted)]">({(p.rate * 100).toFixed(1)}%)</span>
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          </div>

          {/* Per-Class Metrics Table */}
          <Card>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-semibold">
                <ListOrdered className="h-4 w-4 text-[#7C5CFF]" /> Per-Class Precision, Recall & F1
              </h2>
              <select
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value)}
                className="rounded-lg border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-1.5 text-xs text-[var(--text)] focus:border-[#7C5CFF] focus:outline-none"
              >
                <option value="index">Sort: Class Order</option>
                <option value="acc_asc">Sort: Lowest Accuracy First</option>
                <option value="acc_desc">Sort: Highest Accuracy First</option>
                <option value="errors_desc">Sort: Most Errors</option>
              </select>
            </div>
            <div className="max-h-80 overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[var(--surface-elevated)] text-[var(--muted)]">
                  <tr>
                    <th className="px-3 py-2.5">Class</th>
                    <th className="px-3 py-2.5 text-right">Accuracy</th>
                    <th className="px-3 py-2.5 text-right">Precision</th>
                    <th className="px-3 py-2.5 text-right">Recall</th>
                    <th className="px-3 py-2.5 text-right">F1 Score</th>
                    <th className="px-3 py-2.5 text-right">Errors / Total</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]/60">
                  {sortedPerClass.map((row) => (
                    <tr key={row.index} className="hover:bg-[var(--surface-elevated)]/60">
                      <td className="font-num px-3 py-2 font-bold text-[#22D3EE]">{row.label}</td>
                      <td className="font-num px-3 py-2 text-right font-semibold">{(row.accuracy * 100).toFixed(2)}%</td>
                      <td className="font-num px-3 py-2 text-right">{(row.precision * 100).toFixed(2)}%</td>
                      <td className="font-num px-3 py-2 text-right">{(row.recall * 100).toFixed(2)}%</td>
                      <td className="font-num px-3 py-2 text-right">{(row.f1 * 100).toFixed(2)}%</td>
                      <td className="font-num px-3 py-2 text-right text-[var(--muted)]">
                        {row.errors} / {row.support}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {/* Misclassified Samples Gallery */}
          <Card>
            <div className="mb-4">
              <h2 className="text-sm font-semibold">High-Confidence Misclassified Test Samples</h2>
              <p className="text-xs text-[var(--muted)]">
                Real test-set examples where the model was most confidently wrong—useful for error analysis
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-9">
              {metrics.misclassified_samples?.slice(0, 18).map((s) => (
                <div key={s.index} className="card-subtle p-2 text-center">
                  <div className="mx-auto flex h-16 w-16 items-center justify-center overflow-hidden rounded-lg border border-[#FB7185]/30 bg-black">
                    <img src={s.image} alt={`True ${s.true_label}`} className="pixelated h-full w-full object-contain" />
                  </div>
                  <div className="mt-1.5 flex items-center justify-center gap-1 text-[11px] font-num">
                    <span className="font-bold text-[#34D399]">{s.true_label}</span>
                    <span className="text-[var(--muted)]">→</span>
                    <span className="font-bold text-[#FB7185]">{s.pred_label}</span>
                  </div>
                  <p className="font-num text-[10px] text-[var(--muted)]">{(s.confidence * 100).toFixed(0)}%</p>
                </div>
              ))}
            </div>
          </Card>
        </div>
      ) : null}
    </PageTransition>
  )
}
