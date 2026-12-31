import React, { useEffect, useRef, useState } from 'react'
import { Eye, Sparkles, Layers, Flame } from 'lucide-react'
import { api } from '../api'
import DrawingCanvas from '../components/DrawingCanvas'
import {
  Badge,
  Card,
  EmptyState,
  ErrorBanner,
  ModeToggle,
  PageTransition,
  SectionHeader,
} from '../components/UI'

export default function ExplainabilityPage({ initialPayload, onClearPayload }) {
  const canvasRef = useRef(null)
  const [mode, setMode] = useState(initialPayload?.mode || 'digits')
  const [sourceImage, setSourceImage] = useState(initialPayload?.image || null)
  const [targetClass, setTargetClass] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const runExplain = async (imgDataUrl, targetMode = mode, clsIdx = null) => {
    if (!imgDataUrl) {
      setError('Draw a character on the canvas first.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await api.explain({
        image: imgDataUrl,
        mode: targetMode,
        targetClass: clsIdx,
        source: 'canvas',
      })
      setResult(res)
      setTargetClass(clsIdx)
    } catch (e) {
      setError(e.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (initialPayload?.image) {
      setMode(initialPayload.mode || 'digits')
      setSourceImage(initialPayload.image)
      runExplain(initialPayload.image, initialPayload.mode || 'digits', null)
      onClearPayload?.()
    }
  }, [initialPayload])

  const handleAnalyzeCanvas = () => {
    const dataUrl = canvasRef.current?.exportDataUrl()
    if (!dataUrl || !canvasRef.current?.hasInk()) {
      setError('Draw a digit or character first to generate Grad-CAM and feature maps.')
      return
    }
    setSourceImage(dataUrl)
    runExplain(dataUrl, mode, null)
  }

  return (
    <PageTransition>
      <SectionHeader
        title="Explainability"
        subtitle="Inspect exactly which strokes triggered the prediction using real Grad-CAM gradients and CNN activation maps."
        action={
          <ModeToggle
            value={mode}
            onChange={(m) => {
              setMode(m)
              setTargetClass(null)
              if (sourceImage) runExplain(sourceImage, m, null)
            }}
            options={[
              { value: 'digits', label: 'Digits (0–9)' },
              { value: 'characters', label: 'Characters (47)' },
            ]}
          />
        }
      />

      {error && <ErrorBanner message={error} />}

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-4 space-y-4">
          <h2 className="text-sm font-semibold">Input Character</h2>
          <DrawingCanvas
            ref={canvasRef}
            width={300}
            height={300}
            defaultBrush={18}
            placeholder="Draw a character to explain"
          />
          <button
            onClick={handleAnalyzeCanvas}
            disabled={loading}
            className="gradient-btn inline-flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold"
          >
            <Sparkles className="h-4 w-4" />
            {loading ? 'Computing Gradients…' : 'Generate Grad-CAM'}
          </button>
          <p className="text-[11px] leading-relaxed text-[var(--muted)]">
            Grad-CAM computes gradients of the chosen class score with respect to Conv Block 3 feature maps (7×7),
            highlighting the spatial regions that most strongly influenced the prediction.
          </p>
        </Card>

        <div className="lg:col-span-8 space-y-6">
          {!result && !loading ? (
            <Card className="flex min-h-[380px] items-center justify-center">
              <EmptyState
                icon={Eye}
                title="See inside the neural network"
                description="Draw a character on the left (or click Grad-CAM from Live Recognition) to visualize heatmaps and layer activations."
              />
            </Card>
          ) : loading && !result ? (
            <Card className="space-y-4">
              <div className="grid grid-cols-3 gap-3">
                <div className="skeleton h-44 rounded-xl" />
                <div className="skeleton h-44 rounded-xl" />
                <div className="skeleton h-44 rounded-xl" />
              </div>
              <div className="skeleton h-48 rounded-xl" />
            </Card>
          ) : (
            <>
              <Card className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <Flame className="h-4 w-4 text-[#FBBF24]" />
                    <h2 className="text-sm font-semibold">Grad-CAM Attention Maps</h2>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge variant="success">
                      Pred: <strong className="font-num">{result.predicted_label}</strong> ({(result.confidence * 100).toFixed(1)}%)
                    </Badge>
                    <Badge variant="cyan">
                      Target: <strong className="font-num">{result.target_label}</strong>
                    </Badge>
                  </div>
                </div>

                {/* Clickable Top-5 Class Selector for targeted Grad-CAM */}
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-[var(--muted)]">Explain class:</span>
                  {result.top5.map((t) => {
                    const active = result.target_label === t.label
                    return (
                      <button
                        key={t.index}
                        onClick={() => sourceImage && runExplain(sourceImage, mode, t.index)}
                        className={`font-num rounded-lg border px-2.5 py-1 transition ${
                          active
                            ? 'gradient-btn border-transparent'
                            : 'border-[var(--border)] bg-[var(--surface-elevated)] hover:border-[#7C5CFF]/50'
                        }`}
                      >
                        {t.label} ({(t.confidence * 100).toFixed(0)}%)
                      </button>
                    )
                  })}
                </div>

                <div className="grid gap-4 sm:grid-cols-3">
                  {[
                    { title: 'Centered 28×28 Input', img: result.input_28x28, pixel: true },
                    { title: 'Grad-CAM Heatmap', img: result.heatmap, pixel: false },
                    { title: 'Overlay on Input', img: result.overlay, pixel: false },
                  ].map((panel) => (
                    <div key={panel.title} className="card-subtle p-3 text-center">
                      <div className="mx-auto aspect-square max-w-[200px] overflow-hidden rounded-xl border border-[var(--border)] bg-black">
                        <img
                          src={panel.img}
                          alt={panel.title}
                          className={`h-full w-full object-contain ${panel.pixel ? 'pixelated' : ''}`}
                        />
                      </div>
                      <p className="mt-2.5 text-xs font-medium">{panel.title}</p>
                    </div>
                  ))}
                </div>
              </Card>

              {/* CNN Feature Maps */}
              <Card className="space-y-5">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-[#7C5CFF]" />
                  <h2 className="text-sm font-semibold">CNN Feature Map Activations</h2>
                </div>
                <div className="space-y-5">
                  {result.feature_maps.map((fm) => (
                    <div key={fm.layer} className="card-subtle p-4 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <h3 className="text-xs font-semibold">{fm.layer}</h3>
                          <p className="text-[11px] text-[var(--muted)]">{fm.description}</p>
                        </div>
                        <Badge variant="neutral">
                          Top {fm.channels_shown} / {fm.channels_total} filters
                        </Badge>
                      </div>
                      <div className="overflow-x-auto rounded-lg bg-[#0B1020] p-2">
                        <img
                          src={fm.image}
                          alt={fm.layer}
                          className="pixelated mx-auto max-w-full rounded"
                        />
                      </div>
                    </div>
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
