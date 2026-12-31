import React, { useEffect, useState } from 'react'
import { ArrowDown, Cpu, Layers, Workflow, Code2, Sparkles } from 'lucide-react'
import { api } from '../api'
import { Badge, Card, ErrorBanner, PageTransition, SectionHeader, SkeletonCard } from '../components/UI'

const TECH_STACK = [
  { group: 'Deep Learning', items: ['PyTorch', 'torchvision', 'Custom CharacterCNN', 'CRNN + CTC (Exp.)'] },
  { group: 'Computer Vision & ML', items: ['OpenCV', 'NumPy', 'scikit-learn', 'Pillow', 'Matplotlib'] },
  { group: 'Backend API', items: ['FastAPI', 'Uvicorn', 'Pydantic v2', 'SQLite', 'pytest'] },
  { group: 'Frontend Studio', items: ['React 18', 'Vite', 'Tailwind CSS', 'Recharts', 'Framer Motion', 'Lucide Icons'] },
]

export default function AboutPage() {
  const [arch, setArch] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    api
      .architecture()
      .then(setArch)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  return (
    <PageTransition>
      <SectionHeader
        title="About & Architecture"
        subtitle="End-to-end architecture inspected directly from the live PyTorch models, preprocessing pipeline, and stack."
      />

      {error && <ErrorBanner message={error} />}

      {/* Live Model Architecture Cards */}
      {loading ? (
        <SkeletonCard height="h-64" />
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          {Object.entries(arch?.models || {}).map(([key, info]) => (
            <Card key={key} className={info.experimental ? 'lg:col-span-2 border-[#FBBF24]/30' : ''}>
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#7C5CFF]/15 text-[#7C5CFF]">
                    <Layers className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-base font-semibold">{info.display_name}</h2>
                    <p className="text-xs text-[var(--muted)]">
                      {info.num_classes} output classes
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {info.experimental && <Badge variant="warning">Experimental</Badge>}
                  <Badge variant="cyan">
                    <span className="font-num">{info.params.total.toLocaleString()} params</span>
                  </Badge>
                </div>
              </div>

              <div className="space-y-2">
                {info.layers.map((layer, idx) => (
                  <div key={layer.stage} className="relative">
                    <div className="card-subtle flex flex-col justify-between gap-1 px-4 py-3 sm:flex-row sm:items-center">
                      <div>
                        <span className="text-xs font-bold text-[#22D3EE]">{layer.stage}</span>
                        <p className="text-xs text-[var(--muted)]">{layer.layers}</p>
                      </div>
                      <div className="flex items-center gap-3 text-[11px] font-num">
                        <span className="rounded bg-[#7C5CFF]/15 px-2 py-0.5 text-[#A78BFA]">
                          {layer.output_shape}
                        </span>
                        <span className="w-20 text-right text-[var(--muted)]">{layer.params}</span>
                      </div>
                    </div>
                    {idx < info.layers.length - 1 && (
                      <div className="flex justify-center py-0.5 text-[var(--muted)]/50">
                        <ArrowDown className="h-3.5 w-3.5" />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          ))}
        </div>
      )}

      {/* 7-Step Preprocessing Pipeline */}
      {arch?.pipeline_steps && (
        <Card>
          <div className="mb-4 flex items-center gap-2">
            <Workflow className="h-4 w-4 text-[#22D3EE]" />
            <h2 className="text-base font-semibold">Inference Preprocessing Pipeline</h2>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {arch.pipeline_steps.map((s) => (
              <div key={s.step} className="card-subtle p-4 space-y-1.5">
                <span className="font-num inline-flex h-6 w-6 items-center justify-center rounded-lg gradient-btn text-xs font-bold">
                  {s.step}
                </span>
                <h3 className="text-sm font-semibold">{s.name}</h3>
                <p className="text-xs leading-relaxed text-[var(--muted)]">{s.detail}</p>
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* Tech Stack */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {TECH_STACK.map((group) => (
          <Card key={group.group} className="space-y-3">
            <div className="flex items-center gap-2">
              <Code2 className="h-4 w-4 text-[#7C5CFF]" />
              <h3 className="text-sm font-semibold">{group.group}</h3>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {group.items.map((item) => (
                <Badge key={item} variant="neutral">
                  {item}
                </Badge>
              ))}
            </div>
          </Card>
        ))}
      </div>

      {/* Footer note */}
      <Card className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#22D3EE]" />
            <span className="text-sm font-semibold">CodeAlpha_HandwrittenCharacterRecognition</span>
          </div>
          <p className="text-xs text-[var(--muted)]">
            Built for CodeAlpha Machine Learning Internship · Task 3. Every metric, heatmap, confusion matrix, and prediction is computed live from real PyTorch models.
          </p>
        </div>
        <Badge variant="default">
          <Cpu className="h-3 w-3" /> Device: {String(arch?.device || 'CPU').toUpperCase()}
        </Badge>
      </Card>
    </PageTransition>
  )
}
