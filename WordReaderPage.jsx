import React, { useRef, useState } from 'react'
import { Type, FlaskConical, UploadCloud, Sparkles, Clock, AlertTriangle } from 'lucide-react'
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

export default function WordReaderPage() {
  const canvasRef = useRef(null)
  const fileRef = useRef(null)
  const [inputMode, setInputMode] = useState('draw')
  const [engine, setEngine] = useState('segmentation')
  const [uploadFile, setUploadFile] = useState(null)
  const [uploadPreview, setUploadPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleRecognize = async (overrideEngine = engine) => {
    setError(null)
    setLoading(true)
    try {
      let res
      if (inputMode === 'draw') {
        const dataUrl = canvasRef.current?.exportDataUrl()
        if (!dataUrl || !canvasRef.current?.hasInk()) {
          throw new Error('Draw a short word or sequence of characters first.')
        }
        res = await api.predictWord({
          image: dataUrl,
          engine: overrideEngine,
          source: 'canvas',
          saveHistory: true,
        })
      } else {
        if (!uploadFile) throw new Error('Select a word image to upload first.')
        res = await api.predictWordUpload(uploadFile, overrideEngine, true)
      }
      setResult(res)
    } catch (e) {
      setError(e.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  const onFilePick = (file) => {
    if (!file) return
    setUploadFile(file)
    setUploadPreview(URL.createObjectURL(file))
    setResult(null)
  }

  return (
    <PageTransition>
      <SectionHeader
        title="Word Reader"
        subtitle="Bonus multi-character recognition: OpenCV segmentation + EMNIST CNN, or experimental end-to-end CRNN + CTC."
        action={
          <div className="flex flex-wrap gap-2">
            <ModeToggle
              value={inputMode}
              onChange={(v) => {
                setInputMode(v)
                setError(null)
              }}
              options={[
                { value: 'draw', label: 'Draw Word' },
                { value: 'upload', label: 'Upload Word' },
              ]}
            />
            <ModeToggle
              value={engine}
              onChange={(v) => setEngine(v)}
              options={[
                { value: 'segmentation', label: 'Segmented CNN' },
                { value: 'crnn', label: 'CRNN + CTC (Exp.)' },
              ]}
            />
          </div>
        }
      />

      {engine === 'crnn' && (
        <div className="flex items-start gap-3 rounded-2xl border border-[#FBBF24]/40 bg-[#FBBF24]/10 px-4 py-3 text-xs text-[#FBBF24]">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <strong className="font-semibold">Experimental Model:</strong> The CRNN + CTC reader was trained on
            synthetic variable-length words stitched from EMNIST Balanced characters. For neat spaced handwriting,
            <strong className="font-semibold"> Segmented CNN</strong> is usually more accurate and shows per-letter bounding boxes.
          </div>
        </div>
      )}

      {error && <ErrorBanner message={error} />}

      <Card className="space-y-4">
        {inputMode === 'draw' ? (
          <DrawingCanvas
            ref={canvasRef}
            width={920}
            height={260}
            defaultBrush={14}
            minBrush={6}
            maxBrush={28}
            aspectClass="aspect-[920/260]"
            placeholder="Write a short spaced word like CODE or AI 2026"
          />
        ) : (
          <div
            onClick={() => fileRef.current?.click()}
            className="flex min-h-[220px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[var(--border)] bg-[var(--surface-elevated)]/60 p-6 text-center transition hover:border-[#7C5CFF]/60"
          >
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => onFilePick(e.target.files?.[0])}
            />
            {uploadPreview ? (
              <div className="space-y-2">
                <img src={uploadPreview} alt="Word upload" className="mx-auto max-h-40 rounded-lg border border-[var(--border)]" />
                <p className="text-xs text-[var(--muted)]">{uploadFile?.name} — click to replace</p>
              </div>
            ) : (
              <>
                <UploadCloud className="mb-2 h-8 w-8 text-[#7C5CFF]" />
                <p className="text-sm font-semibold">Click to upload a single-line handwritten word</p>
                <p className="mt-1 text-xs text-[var(--muted)]">Best results with clear spacing between characters</p>
              </>
            )}
          </div>
        )}

        <div className="flex flex-wrap gap-3">
          <button
            onClick={() => handleRecognize(engine)}
            disabled={loading}
            className="gradient-btn inline-flex items-center gap-2 rounded-xl px-6 py-2.5 text-sm font-semibold"
          >
            <Sparkles className="h-4 w-4" />
            {loading ? 'Reading Word…' : engine === 'crnn' ? 'Read with CRNN + CTC' : 'Segment & Read Word'}
          </button>
          <button
            onClick={() => {
              const other = engine === 'segmentation' ? 'crnn' : 'segmentation'
              setEngine(other)
              handleRecognize(other)
            }}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl border border-[var(--border)] px-4 py-2.5 text-xs font-medium text-[var(--muted)] transition hover:text-[var(--text)]"
          >
            Compare with {engine === 'segmentation' ? 'CRNN (Exp.)' : 'Segmented CNN'}
          </button>
        </div>
      </Card>

      {/* Output */}
      {!result && !loading ? (
        <Card>
          <EmptyState
            icon={Type}
            title="Write or upload a word to decode"
            description="Segmented CNN finds each character bounding box and runs the 47-class EMNIST CNN. Experimental CRNN+CTC decodes the full sequence directly."
          />
        </Card>
      ) : loading ? (
        <Card className="space-y-4">
          <div className="skeleton h-20 rounded-xl" />
          <div className="skeleton h-32 rounded-xl" />
        </Card>
      ) : (
        <div className="space-y-6">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  {result.experimental ? (
                    <Badge variant="warning">
                      <FlaskConical className="h-3 w-3" /> Experimental CRNN + CTC
                    </Badge>
                  ) : (
                    <Badge variant="cyan">OpenCV Segmentation + EMNIST CNN</Badge>
                  )}
                  <Badge variant="neutral">
                    <Clock className="h-3 w-3" />
                    <span className="font-num">{result.latency_ms.toFixed(1)} ms</span>
                  </Badge>
                </div>
                <p className="mt-3 text-xs uppercase tracking-wider text-[var(--muted)]">Decoded Text</p>
                <p className="font-num mt-1 text-4xl font-extrabold tracking-widest gradient-text sm:text-5xl">
                  {result.predicted_text || '(empty)'}
                </p>
              </div>
              <div className="text-right">
                <p className="text-xs text-[var(--muted)]">Mean Confidence</p>
                <p className="font-num text-3xl font-bold text-[#34D399]">
                  {(result.confidence * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            {result.annotated_image && (
              <div className="mt-5 overflow-hidden rounded-xl border border-[var(--border)] bg-black p-3">
                <img
                  src={result.annotated_image}
                  alt="Segmented word overlay"
                  className="mx-auto max-h-44 object-contain"
                />
              </div>
            )}
          </Card>

          {result.engine === 'segmentation' && result.characters?.length > 0 && (
            <Card>
              <h3 className="mb-4 text-sm font-semibold">
                Segmented Characters ({result.characters.length})
              </h3>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
                {result.characters.map((ch) => (
                  <div key={ch.position} className="card-subtle p-3 text-center">
                    <div className="mx-auto flex h-16 w-16 items-center justify-center overflow-hidden rounded-lg border border-[var(--border)] bg-black">
                      <img src={ch.crop_28x28} alt={ch.label} className="pixelated h-full w-full object-contain" />
                    </div>
                    <p className="font-num mt-2 text-2xl font-bold gradient-text">{ch.label}</p>
                    <p className="font-num text-xs text-[#34D399]">{(ch.confidence * 100).toFixed(1)}%</p>
                    {ch.top3 && (
                      <p className="mt-1 font-num text-[10px] text-[var(--muted)]">
                        {ch.top3.slice(1).map((a) => `${a.label}:${(a.confidence * 100).toFixed(0)}%`).join(' ')}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>
      )}
    </PageTransition>
  )
}
