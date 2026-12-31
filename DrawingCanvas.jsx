import React, { useEffect, useImperativeHandle, useRef, useState, forwardRef } from 'react'
import { Undo2, Trash2, Brush } from 'lucide-react'

const DrawingCanvas = forwardRef(function DrawingCanvas(
  {
    width = 360,
    height = 360,
    defaultBrush = 18,
    minBrush = 6,
    maxBrush = 34,
    onStrokeEnd,
    placeholder = 'Draw here with mouse or touch',
    aspectClass = 'aspect-square',
  },
  ref
) {
  const canvasRef = useRef(null)
  const isDrawingRef = useRef(false)
  const lastPointRef = useRef(null)
  const historyRef = useRef([])
  const [brushSize, setBrushSize] = useState(defaultBrush)
  const [hasInk, setHasInk] = useState(false)
  const [canUndo, setCanUndo] = useState(false)

  // Always maintain a clean white-background canvas internally for consistent dark-ink-on-white export
  // while displaying a stylish high-contrast dark surface via CSS filter in dark mode? Actually
  // better UX: draw bright cyan-white ink on dark canvas in dark mode, dark ink on white in light mode,
  // and ALWAYS export white-on-black or black-on-white transparently? Let's keep white ink on #0B1020
  // visually in canvas using an offscreen export canvas (black ink on white background) so it looks native!
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.fillStyle = '#000000'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    historyRef.current = []
    setHasInk(false)
    setCanUndo(false)
  }, [width, height])

  const getCoords = (e) => {
    const canvas = canvasRef.current
    const rect = canvas.getBoundingClientRect()
    const scaleX = canvas.width / rect.width
    const scaleY = canvas.height / rect.height
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    }
  }

  const pushSnapshot = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const snap = ctx.getImageData(0, 0, canvas.width, canvas.height)
    historyRef.current.push(snap)
    if (historyRef.current.length > 25) historyRef.current.shift()
    setCanUndo(historyRef.current.length > 0)
  }

  const handlePointerDown = (e) => {
    e.preventDefault()
    const canvas = canvasRef.current
    if (!canvas) return
    canvas.setPointerCapture?.(e.pointerId)
    pushSnapshot()
    isDrawingRef.current = true
    const pt = getCoords(e)
    lastPointRef.current = pt
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.fillStyle = '#FFFFFF'
    ctx.beginPath()
    ctx.arc(pt.x, pt.y, brushSize / 2, 0, Math.PI * 2)
    ctx.fill()
    setHasInk(true)
  }

  const handlePointerMove = (e) => {
    if (!isDrawingRef.current) return
    e.preventDefault()
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const pt = getCoords(e)
    const prev = lastPointRef.current || pt
    ctx.strokeStyle = '#FFFFFF'
    ctx.lineWidth = brushSize
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.moveTo(prev.x, prev.y)
    ctx.lineTo(pt.x, pt.y)
    ctx.stroke()
    lastPointRef.current = pt
  }

  const handlePointerUp = () => {
    if (!isDrawingRef.current) return
    isDrawingRef.current = false
    lastPointRef.current = null
    if (onStrokeEnd) onStrokeEnd()
  }

  const clear = () => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.fillStyle = '#000000'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    historyRef.current = []
    setHasInk(false)
    setCanUndo(false)
  }

  const undo = () => {
    const canvas = canvasRef.current
    if (!canvas || historyRef.current.length === 0) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const snap = historyRef.current.pop()
    ctx.putImageData(snap, 0, 0)
    setCanUndo(historyRef.current.length > 0)
    // Check if any ink remains
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data
    let found = false
    for (let i = 0; i < data.length; i += 16) {
      if (data[i] > 20) {
        found = true
        break
      }
    }
    setHasInk(found)
  }

  const exportDataUrl = () => {
    const canvas = canvasRef.current
    if (!canvas) return null
    return canvas.toDataURL('image/png')
  }

  useImperativeHandle(ref, () => ({
    clear,
    undo,
    exportDataUrl,
    hasInk: () => hasInk,
  }))

  return (
    <div className="space-y-3">
      <div
        className={`relative w-full overflow-hidden rounded-2xl border-2 border-[var(--border)] bg-[#070B16] shadow-inner transition-colors focus-within:border-[#7C5CFF] ${aspectClass}`}
      >
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="h-full w-full cursor-crosshair touch-none block"
        />
        {!hasInk && (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-slate-500/80 select-none">
            <Brush className="mb-2 h-7 w-7 opacity-40" />
            <span className="text-sm font-medium">{placeholder}</span>
          </div>
        )}
      </div>

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3.5 py-2.5">
        <div className="flex items-center gap-3">
          <Brush className="h-4 w-4 text-[#7C5CFF]" />
          <label className="text-xs font-medium text-[var(--muted)]">Brush</label>
          <input
            type="range"
            min={minBrush}
            max={maxBrush}
            value={brushSize}
            onChange={(e) => setBrushSize(Number(e.target.value))}
            className="h-1.5 w-24 cursor-pointer appearance-none rounded-lg bg-[var(--border)] accent-[#7C5CFF]"
          />
          <span className="font-num w-8 text-right text-xs text-[var(--muted)]">{brushSize}px</span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={undo}
            disabled={!canUndo}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-1.5 text-xs font-medium transition hover:border-[#7C5CFF]/50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Undo2 className="h-3.5 w-3.5" /> Undo
          </button>
          <button
            type="button"
            onClick={clear}
            disabled={!hasInk}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#FB7185]/30 px-3 py-1.5 text-xs font-medium text-[#FB7185] transition hover:bg-[#FB7185]/10 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" /> Clear
          </button>
        </div>
      </div>
    </div>
  )
})

export default DrawingCanvas
