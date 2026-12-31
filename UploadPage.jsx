import React, { useRef, useState } from 'react'
import { UploadCloud, Image as ImageIcon, ArrowRight, Sparkles, Clock } from 'lucide-react'
import { api } from '../api'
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

const STEP_LABELS = [
  { key: 'grayscale', title: '1. Grayscale', desc: 'Luminance conversion' },
  { key: 'inverted', title: '2. Invert & Clean', desc: 'White-on-black + denoise' },
  { key: 'cropped', title: '3. Bounding Crop', desc: 'Tight around ink' },
  { key: 'resized_20x20', title: '4. 20×20 Fit', desc: 'Aspect ratio preserved' },
  { key: 'centered_28x28', title: '5. 28×28 Center', desc: 'Centered by mass' },
]

export default function UploadPage() {
  const inputRef = useRef(null)
  const [mode, setMode] = useState('digits')
  const [dragActive, setDragActive] = useState(false)
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleFile = async (selectedFile, targetMode = mode) => {
    if (!selectedFile) return
    if (!selectedFile.type.startsWith('image/')) {
      setError('Please upload a valid image file (PNG, JPG, WEBP, or BMP).')
      return
    }
    setFile(selectedFile)
    const objUrl = URL.createObjectURL(selectedFile)
    setPreviewUrl(objUrl)
    setLoading(true)
    setError(null)
    try {
      const res = await api.predictUpload(selectedFile, targetMode, true)
      setResult(res)
    } catch (e) {
      setError(e.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragActive(false)
    const dropped = e.dataTransfer.files?.[0]
    if (dropped) handleFile(dropped)
  }

  const handleModeChange = (nextMode) => {
    setMode(nextMode)
    if (file) handleFile(file, nextMode)
  }

  return (
    <PageTransition>
      <SectionHeader
        title="Upload Image"
        subtitle="Drag & drop a photo or screenshot of a handwritten character to inspect every preprocessing step before CNN classification."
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
        {/* Drop Zone */}
        <Card className="lg:col-span-5 space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragActive(true)
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            className={`flex min-h-[270px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition-all ${
              dragActive
                ? 'border-[#22D3EE] bg-[#22D3EE]/10'
                : 'border-[var(--border)] bg-[var(--surface-elevated)]/60 hover:border-[#7C5CFF]/60'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp,image/bmp"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            {previewUrl ? (
              <div className="space-y-3">
                <img
                  src={previewUrl}
                  alt="Uploaded preview"
                  className="mx-auto max-h-48 rounded-xl border border-[var(--border)] object-contain bg-white/5"
                />
                <p className="text-xs font-medium text-[var(--muted)]">{file?.name}</p>
                <span className="inline-block text-xs text-[#22D3EE] underline">Click or drop to replace</span>
              </div>
            ) : (
              <>
                <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-[#7C5CFF]/15 text-[#7C5CFF]">
                  <UploadCloud className="h-7 w-7" />
                </div>
                <p className="text-sm font-semibold">Drop character image here</p>
                <p className="mt-1 text-xs text-[var(--muted)]">
                  or click to browse · PNG, JPG, WEBP, BMP (max 10 MB)
                </p>
                <p className="mt-3 text-[11px] text-[var(--muted)]">
                  Works with dark-on-light scans or white-on-black drawings
                </p>
              </>
            )}
          </div>

          {file && (
            <button
              onClick={() => handleFile(file, mode)}
              disabled={loading}
              className="gradient-btn inline-flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold"
            >
              <Sparkles className="h-4 w-4" />
              {loading ? 'Processing…' : 'Re-run Classification'}
            </button>
          )}
        </Card>

        {/* Prediction Card */}
        <Card className="lg:col-span-7">
          {!result && !loading ? (
            <div className="flex h-full min-h-[270px] items-center justify-center">
              <EmptyState
                icon={ImageIcon}
                title="No image classified yet"
                description="Upload a handwritten digit or letter to see the top-5 predictions and full preprocessing pipeline."
              />
            </div>
          ) : loading && !result ? (
            <div className="space-y-4">
              <div className="skeleton h-20 rounded-xl" />
              <div className="skeleton h-6 rounded-lg" />
              <div className="skeleton h-6 rounded-lg" />
              <div className="skeleton h-6 rounded-lg" />
            </div>
          ) : (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border)] pb-4">
                <div>
                  <div className="flex items-center gap-2">
                    <Badge variant="default">
                      {result.model_name === 'mnist' ? 'MNIST CNN' : 'EMNIST Balanced CNN'}
                    </Badge>
                    <Badge variant="cyan">
                      <Clock className="h-3 w-3" />
                      <span className="font-num">{result.latency_ms.toFixed(1)} ms</span>
                    </Badge>
                  </div>
                  <div className="mt-2 flex items-baseline gap-3">
                    <span className="font-num text-5xl font-extrabold gradient-text">
                      {result.predicted_label}
                    </span>
                    <span className="font-num text-xl font-bold text-[#34D399]">
                      {(result.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
                <div className="text-center">
                  <img
                    src={result.preview_28x28}
                    alt="Normalized 28x28"
                    className="pixelated h-24 w-24 rounded-xl border border-[#22D3EE]/40 bg-black p-1"
                  />
                  <p className="font-num mt-1 text-[11px] text-[var(--muted)]">Final 28×28</p>
                </div>
              </div>

              <div className="space-y-3">
                {result.top5.map((t, i) => (
                  <ConfidenceBar key={`${t.label}-${i}`} rank={i + 1} label={t.label} confidence={t.confidence} isTop={i === 0} />
                ))}
              </div>
            </div>
          )}
        </Card>
      </div>

      {/* Preprocessing Step Strip */}
      {result?.preprocessing_steps && (
        <Card>
          <div className="mb-4">
            <h2 className="text-base font-semibold">Preprocessing Pipeline Breakdown</h2>
            <p className="text-xs text-[var(--muted)]">
              Exact image transformations applied to match MNIST / EMNIST training distribution
            </p>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5">
            {STEP_LABELS.map((step, i) => {
              const imgSrc = result.preprocessing_steps[step.key]
              if (!imgSrc) return null
              return (
                <div key={step.key} className="relative card-subtle p-3 text-center">
                  <div className="mx-auto flex h-28 w-28 items-center justify-center overflow-hidden rounded-xl border border-[var(--border)] bg-black">
                    <img
                      src={imgSrc}
                      alt={step.title}
                      className={`h-full w-full object-contain ${i >= 3 ? 'pixelated' : ''}`}
                    />
                  </div>
                  <p className="mt-2.5 text-xs font-semibold">{step.title}</p>
                  <p className="text-[11px] text-[var(--muted)]">{step.desc}</p>
                  {i < STEP_LABELS.length - 1 && (
                    <ArrowRight className="absolute -right-2.5 top-1/2 hidden h-4 w-4 -translate-y-1/2 text-[#7C5CFF] lg:block" />
                  )}
                </div>
              )
            })}
          </div>
        </Card>
      )}
    </PageTransition>
  )
}
