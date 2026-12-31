import React, { useRef, useState } from 'react'
import { Sparkles, Eye, Clock, ScanLine, Zap } from 'lucide-react'
import { api } from '../api'
import DrawingCanvas from '../components/DrawingCanvas'
import {
  Badge,
  Card,
  ConfidenceBar,
  EmptyState,
  ErrorBanner,
  ModeToggle,
  PageTransition,
  SectionHeader,
} from '../components/UI'

export default function LiveRecognitionPage({ onInspectExplain }) {
  const canvasRef = useRef(null)
  const [mode, setMode] = useState('digits')
  const [autoPredict, setAutoPredict] = useState(true)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const runPredict = async (overrideMode = mode) => {
    const dataUrl = canvasRef.current?.exportDataUrl()
    if (!dataUrl || !canvasRef.current?.hasInk()) {
      setError('Draw a digit or character on the canvas first.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await api.predictCanvas({
        image: dataUrl,
        mode: overrideMode,
        source: 'canvas',
        saveHistory: true,
      })
      setResult(res)
    } catch (e) {
      setError(e.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  const handleModeChange = (nextMode) => {
    setMode(nextMode)
    if (canvasRef.current?.hasInk()) {
      runPredict(nextMode)
    }
  }

  const handleStrokeEnd = () => {
    if (autoPredict && canvasRef.current?.hasInk()) {
      runPredict(mode)
    }
  }

  const handleExplainJump = () => {
    const dataUrl = canvasRef.current?.exportDataUrl()
    if (dataUrl && onInspectExplain) {
      onInspectExplain({ image: dataUrl, mode })
    }
  }

  return (
    <PageTransition>
      <SectionHeader
        title="Live Recognition"
        subtitle="Draw with mouse or touch and watch the CNN classify in real time using the exact training-matched 28×28 pipeline."
        action={
          <ModeToggle
            value={mode}
            onChange={handleModeChange}
            options={[
              { value: 'digits', label: 'Digits (0–9)' },
              { value: 'characters', label: 'Characters (47)' },
            ]}
          />
        }
      />

      {error && <ErrorBanner message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Canvas Column */}
        <Card className="lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold">Drawing Canvas</h2>
              <p className="text-xs text-[var(--muted)]">
                {mode === 'digits' ? 'Draw a single digit (0–9)' : 'Draw a digit, uppercase, or lowercase character'}
              </p>
            </div>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-[var(--muted)]">
              <input
                type="checkbox"
                checked={autoPredict}
                onChange={(e) => setAutoPredict(e.target.checked)}
                className="h-3.5 w-3.5 rounded accent-[#7C5CFF]"
              />
              Auto-predict on stroke
            </label>
          </div>

          <DrawingCanvas
            ref={canvasRef}
            width={360}
            height={360}
            defaultBrush={20}
            onStrokeEnd={handleStrokeEnd}
            placeholder={mode === 'digits' ? 'Draw a digit like 7 or 3' : 'Draw a letter like A, G, or e'}
          />

          <div className="flex flex-wrap gap-2.5">
            <button
              onClick={() => runPredict(mode)}
              disabled={loading}
              className="gradient-btn inline-flex flex-1 items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold"
            >
              <Sparkles className="h-4 w-4" />
              {loading ? 'Classifying…' : 'Predict Character'}
            </button>
            {result && onInspectExplain && (
              <button
                onClick={handleExplainJump}
                className="inline-flex items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-4 py-2.5 text-sm font-medium transition hover:border-[#22D3EE]/50 hover:text-[#22D3EE]"
              >
                <Eye className="h-4 w-4" /> Grad-CAM
              </button>
            )}
          </div>
        </Card>

        {/* Results Column */}
        <div className="lg:col-span-6 space-y-6">
          {!result && !loading ? (
            <Card className="h-full flex items-center justify-center min-h-[420px]">
              <EmptyState
                icon={ScanLine}
                title="Ready for your handwriting"
                description="Draw a character on the left canvas. The model will display its top-5 probabilities and the exact centered 28×28 input image."
              />
            </Card>
          ) : loading && !result ? (
            <Card className="space-y-4">
              <div className="skeleton h-28 rounded-2xl" />
              <div className="skeleton h-8 rounded-lg" />
              <div className="skeleton h-8 rounded-lg" />
              <div className="skeleton h-8 rounded-lg" />
            </Card>
          ) : (
            <>
              {/* Hero Prediction + 28x28 Preview */}
              <Card>
                <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge variant="default">
                        {result.model_name === 'mnist' ? 'MNIST CNN' : 'EMNIST Balanced CNN'}
                      </Badge>
                      <Badge variant="cyan">
                        <Clock className="h-3 w-3" />
                        <span className="font-num">{result.latency_ms.toFixed(1)} ms</span>
                      </Badge>
                    </div>
                    <p className="text-xs uppercase tracking-wider text-[var(--muted)]">Predicted Output</p>
                    <div className="flex items-baseline gap-4">
                      <span className="font-num text-6xl font-extrabold gradient-text leading-none">
                        {result.predicted_label}
                      </span>
                      <div>
                        <p className="font-num text-2xl font-bold text-[#34D399]">
                          {(result.confidence * 100).toFixed(1)}%
                        </p>
                        <p className="text-xs text-[var(--muted)]">Confidence</p>
                      </div>
                    </div>
                  </div>

                  {/* Exact 28x28 model view */}
                  <div className="flex flex-col items-center gap-2">
                    <div className="overflow-hidden rounded-xl border border-[#22D3EE]/40 bg-black p-1 shadow-lg">
                      <img
                        src={result.preview_28x28}
                        alt="Exact 28x28 model input"
                        className="pixelated h-28 w-28 rounded-lg object-contain"
                      />
                    </div>
                    <span className="font-num text-[11px] text-[var(--muted)]">
                      Model input (28×28)
                    </span>
                  </div>
                </div>
              </Card>

              {/* Top-5 Confidence Bars */}
              <Card>
                <div className="mb-4 flex items-center justify-between">
                  <h3 className="flex items-center gap-2 text-sm font-semibold">
                    <Zap className="h-4 w-4 text-[#7C5CFF]" /> Top-5 Predictions
                  </h3>
                  <span className="text-xs text-[var(--muted)]">Softmax probabilities</span>
                </div>
                <div className="space-y-3.5">
                  {result.top5.map((item, idx) => (
                    <ConfidenceBar
                      key={`${item.label}-${idx}`}
                      rank={idx + 1}
                      label={item.label}
                      confidence={item.confidence}
                      isTop={idx === 0}
                    />
                  ))}
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </PageTransition>
  )
}
