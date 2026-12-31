import React, { useEffect, useState } from 'react'
import {
  Activity,
  Award,
  Cpu,
  Database,
  Layers,
  PenTool,
  Upload,
  Zap,
  ArrowRight,
  CheckCircle2,
  FlaskConical,
} from 'lucide-react'
import { api } from '../api'
import { Badge, Card, ErrorBanner, MetricCard, PageTransition, SkeletonCard } from '../components/UI'

export default function OverviewPage({ onNavigate }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const load = async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await api.overview()
      setData(res)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [])

  const mnist = data?.mnist?.summary
  const emnist = data?.emnist?.summary
  const crnn = data?.crnn
  const stats = data?.dataset_stats

  return (
    <PageTransition>
      {/* Hero Section */}
      <div className="card relative overflow-hidden p-6 sm:p-8 md:p-10">
        <div
          className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full opacity-25 blur-3xl"
          style={{ background: 'radial-gradient(circle, #7C5CFF 0%, transparent 70%)' }}
        />
        <div
          className="pointer-events-none absolute -bottom-24 left-1/3 h-64 w-64 rounded-full opacity-20 blur-3xl"
          style={{ background: 'radial-gradient(circle, #22D3EE 0%, transparent 70%)' }}
        />

        <div className="relative flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="default">CodeAlpha ML Internship · Task 3</Badge>
              <Badge variant="cyan">PyTorch + FastAPI + React</Badge>
              {data?.device && (
                <Badge variant="success">
                  <Cpu className="h-3 w-3" /> {String(data.device).toUpperCase()}
                </Badge>
              )}
            </div>
            <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl lg:text-5xl">
              <span className="gradient-text">Handwritten Character</span>
              <br />
              <span>Recognition Studio</span>
            </h1>
            <p className="text-sm leading-relaxed text-[var(--muted)] sm:text-base">
              Draw or upload digits, letters, and full words—powered by custom BatchNorm CNNs trained on{' '}
              <strong className="text-[var(--text)]">MNIST</strong> (10 classes) and orientation-verified{' '}
              <strong className="text-[var(--text)]">EMNIST Balanced</strong> (47 classes), complete with Grad-CAM
              explainability and live evaluation metrics.
            </p>
            <div className="flex flex-wrap gap-3 pt-1">
              <button
                onClick={() => onNavigate('live')}
                className="gradient-btn inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold"
              >
                <PenTool className="h-4 w-4" /> Try Live Canvas <ArrowRight className="h-4 w-4" />
              </button>
              <button
                onClick={() => onNavigate('upload')}
                className="inline-flex items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-5 py-2.5 text-sm font-semibold transition hover:border-[#7C5CFF]/50"
              >
                <Upload className="h-4 w-4 text-[#22D3EE]" /> Upload Image
              </button>
              <button
                onClick={() => onNavigate('performance')}
                className="inline-flex items-center gap-2 rounded-xl border border-[var(--border)] px-4 py-2.5 text-sm font-medium text-[var(--muted)] transition hover:text-[var(--text)]"
              >
                View Metrics
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:min-w-[280px]">
            <div className="card-subtle p-4 text-center">
              <p className="text-[11px] uppercase tracking-wider text-[var(--muted)]">MNIST Test</p>
              <p className="font-num mt-1 text-2xl font-bold text-[#34D399]">
                {mnist ? `${(mnist.accuracy * 100).toFixed(2)}%` : '—'}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--muted)]">10 digits</p>
            </div>
            <div className="card-subtle p-4 text-center">
              <p className="text-[11px] uppercase tracking-wider text-[var(--muted)]">EMNIST Test</p>
              <p className="font-num mt-1 text-2xl font-bold text-[#22D3EE]">
                {emnist ? `${(emnist.accuracy * 100).toFixed(2)}%` : '—'}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--muted)]">47 classes</p>
            </div>
            <div className="card-subtle p-4 text-center">
              <p className="text-[11px] uppercase tracking-wider text-[var(--muted)]">Macro F1</p>
              <p className="font-num mt-1 text-2xl font-bold text-[#7C5CFF]">
                {emnist ? `${(emnist.f1_macro * 100).toFixed(1)}%` : '—'}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--muted)]">EMNIST Balanced</p>
            </div>
            <div className="card-subtle p-4 text-center">
              <p className="text-[11px] uppercase tracking-wider text-[var(--muted)]">Logged Runs</p>
              <p className="font-num mt-1 text-2xl font-bold">
                {data ? data.total_predictions_logged : '—'}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--muted)]">SQLite history</p>
            </div>
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={load} />}

      {/* KPI Metric Row */}
      {loading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[1, 2, 3, 4].map((k) => (
            <SkeletonCard key={k} height="h-28" />
          ))}
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="MNIST Accuracy"
            value={mnist ? `${(mnist.accuracy * 100).toFixed(2)}%` : 'Pending'}
            sub={mnist ? `${mnist.correct_samples.toLocaleString()} / ${mnist.test_samples.toLocaleString()} correct` : 'Train model first'}
            icon={Award}
            accent="success"
          />
          <MetricCard
            label="EMNIST Balanced Acc"
            value={emnist ? `${(emnist.accuracy * 100).toFixed(2)}%` : 'Pending'}
            sub={emnist ? `${emnist.correct_samples.toLocaleString()} / ${emnist.test_samples.toLocaleString()} correct` : 'Train model first'}
            icon={Activity}
            accent="cyan"
          />
          <MetricCard
            label="EMNIST Parameters"
            value={emnist ? `${(emnist.params_total / 1000).toFixed(0)}K` : '—'}
            sub={emnist ? `MNIST: ${(mnist?.params_total / 1000 || 0).toFixed(0)}K trainable` : 'Custom 3-block CNN'}
            icon={Layers}
            accent="violet"
          />
          <MetricCard
            label="Batch Inference"
            value={mnist ? `${mnist.inference_ms_per_sample.toFixed(2)} ms` : '—'}
            sub="Per image on official test split"
            icon={Zap}
            accent="warning"
          />
        </div>
      )}

      {/* Dataset & Model Summary Cards */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#7C5CFF]/15 text-[#7C5CFF]">
                <Database className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold">Datasets Summary</h2>
                <p className="text-xs text-[var(--muted)]">Verified splits with zero train/test leakage</p>
              </div>
            </div>
            <Badge variant="success">
              <CheckCircle2 className="h-3 w-3" /> Orientation Fixed
            </Badge>
          </div>

          <div className="space-y-3">
            {[stats?.mnist, stats?.emnist].map((ds, i) => {
              if (!ds) return <SkeletonCard key={i} height="h-24" />
              return (
                <div key={ds.name} className="card-subtle p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold">{ds.name}</span>
                    <Badge variant={i === 0 ? 'default' : 'cyan'}>{ds.num_classes} classes</Badge>
                  </div>
                  <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
                    <div>
                      <span className="text-[var(--muted)]">Train</span>
                      <p className="font-num font-semibold">{ds.train_count.toLocaleString()}</p>
                    </div>
                    <div>
                      <span className="text-[var(--muted)]">Val (10%)</span>
                      <p className="font-num font-semibold">{ds.val_count.toLocaleString()}</p>
                    </div>
                    <div>
                      <span className="text-[var(--muted)]">Test</span>
                      <p className="font-num font-semibold">{ds.test_count.toLocaleString()}</p>
                    </div>
                  </div>
                  <div className="mt-2.5 flex flex-wrap items-center gap-3 text-[11px] text-[var(--muted)]">
                    <span className="font-num">mean={ds.mean}</span>
                    <span className="font-num">std={ds.std}</span>
                    <span>null pixels: {ds.null_pixels}</span>
                  </div>
                </div>
              )
            })}
          </div>
        </Card>

        <Card>
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#22D3EE]/15 text-[#22D3EE]">
                <Layers className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold">Trained Models Snapshot</h2>
                <p className="text-xs text-[var(--muted)]">Real checkpoint metrics from JSON reports</p>
              </div>
            </div>
          </div>

          <div className="space-y-3">
            {[
              { label: 'MNIST Digits CNN', m: mnist, accent: 'text-[#34D399]', page: 'performance' },
              { label: 'EMNIST Balanced CNN', m: emnist, accent: 'text-[#22D3EE]', page: 'performance' },
            ].map(({ label, m, accent }) => (
              <div key={label} className="card-subtle p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold">{label}</span>
                  <span className={`font-num text-sm font-bold ${accent}`}>
                    {m ? `${(m.accuracy * 100).toFixed(2)}% acc` : 'Pending'}
                  </span>
                </div>
                {m ? (
                  <div className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs text-[var(--muted)] sm:grid-cols-4">
                    <div>
                      F1 Macro <span className="font-num block font-semibold text-[var(--text)]">{(m.f1_macro * 100).toFixed(2)}%</span>
                    </div>
                    <div>
                      Precision <span className="font-num block font-semibold text-[var(--text)]">{(m.precision_macro * 100).toFixed(2)}%</span>
                    </div>
                    <div>
                      Best Epoch <span className="font-num block font-semibold text-[var(--text)]">#{m.best_epoch}</span>
                    </div>
                    <div>
                      Train Time <span className="font-num block font-semibold text-[var(--text)]">{m.training_seconds.toFixed(0)}s</span>
                    </div>
                  </div>
                ) : (
                  <p className="mt-1 text-xs text-[var(--muted)]">Run training script to generate real metrics.</p>
                )}
              </div>
            ))}

            {/* Experimental CRNN summary */}
            <div className="card-subtle border-[#FBBF24]/30 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FlaskConical className="h-4 w-4 text-[#FBBF24]" />
                  <span className="font-semibold">CRNN + CTC Word Reader</span>
                </div>
                <Badge variant="warning">Experimental</Badge>
              </div>
              {crnn ? (
                <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs text-[var(--muted)]">
                  <div>
                    Word Acc <span className="font-num block font-semibold text-[var(--text)]">{(crnn.word_accuracy * 100).toFixed(1)}%</span>
                  </div>
                  <div>
                    Char Acc <span className="font-num block font-semibold text-[var(--text)]">{(crnn.char_accuracy * 100).toFixed(1)}%</span>
                  </div>
                  <div>
                    CER <span className="font-num block font-semibold text-[#FBBF24]">{(crnn.cer * 100).toFixed(2)}%</span>
                  </div>
                </div>
              ) : (
                <p className="mt-1 text-xs text-[var(--muted)]">
                  Synthetic EMNIST word recognizer will appear once bonus training completes.
                </p>
              )}
            </div>
          </div>
        </Card>
      </div>
    </PageTransition>
  )
}
