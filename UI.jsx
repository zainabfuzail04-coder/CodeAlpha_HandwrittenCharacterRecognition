import React from 'react'
import { motion } from 'framer-motion'
import { AlertCircle, RefreshCw } from 'lucide-react'

export function PageTransition({ children }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -6 }}
      transition={{ duration: 0.22, ease: 'easeOut' }}
      className="space-y-6"
    >
      {children}
    </motion.div>
  )
}

export function Card({ children, className = '', hover = false }) {
  return (
    <div
      className={`card p-5 md:p-6 ${
        hover ? 'transition-all duration-200 hover:-translate-y-0.5 hover:border-[#7C5CFF]/50' : ''
      } ${className}`}
    >
      {children}
    </div>
  )
}

export function Badge({ children, variant = 'default', className = '' }) {
  const styles = {
    default: 'bg-[#7C5CFF]/15 text-[#A78BFA] border-[#7C5CFF]/30',
    cyan: 'bg-[#22D3EE]/15 text-[#22D3EE] border-[#22D3EE]/30',
    success: 'bg-[#34D399]/15 text-[#34D399] border-[#34D399]/30',
    warning: 'bg-[#FBBF24]/15 text-[#FBBF24] border-[#FBBF24]/30',
    error: 'bg-[#FB7185]/15 text-[#FB7185] border-[#FB7185]/30',
    neutral: 'bg-slate-500/10 text-[var(--muted)] border-[var(--border)]',
  }
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${styles[variant] || styles.default} ${className}`}
    >
      {children}
    </span>
  )
}

export function SectionHeader({ title, subtitle, action }) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <h1 className="text-2xl font-bold tracking-tight md:text-3xl">
          <span className="gradient-text">{title}</span>
        </h1>
        {subtitle && <p className="mt-1 text-sm text-[var(--muted)]">{subtitle}</p>}
      </div>
      {action && <div className="flex flex-wrap items-center gap-2">{action}</div>}
    </div>
  )
}

export function MetricCard({ label, value, sub, icon: Icon, accent = 'violet' }) {
  const iconColors = {
    violet: 'bg-[#7C5CFF]/15 text-[#7C5CFF]',
    cyan: 'bg-[#22D3EE]/15 text-[#22D3EE]',
    success: 'bg-[#34D399]/15 text-[#34D399]',
    warning: 'bg-[#FBBF24]/15 text-[#FBBF24]',
    error: 'bg-[#FB7185]/15 text-[#FB7185]',
  }
  return (
    <Card hover className="relative overflow-hidden">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-[var(--muted)]">{label}</p>
          <p className="font-num mt-2 text-2xl font-bold tracking-tight md:text-3xl">{value}</p>
          {sub && <p className="mt-1.5 text-xs text-[var(--muted)]">{sub}</p>}
        </div>
        {Icon && (
          <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${iconColors[accent] || iconColors.violet}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </Card>
  )
}

export function SkeletonCard({ height = 'h-32' }) {
  return <div className={`card skeleton ${height} w-full`} />
}

export function ErrorBanner({ message, onRetry }) {
  return (
    <div className="flex flex-col items-start justify-between gap-3 rounded-2xl border border-[#FB7185]/40 bg-[#FB7185]/10 px-4 py-3 text-sm text-[#FB7185] sm:flex-row sm:items-center">
      <div className="flex items-center gap-2.5">
        <AlertCircle className="h-4 w-4 shrink-0" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#FB7185]/40 px-3 py-1 text-xs font-medium hover:bg-[#FB7185]/15"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface-elevated)]/50 px-6 py-12 text-center">
      {Icon && (
        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#7C5CFF]/15 text-[#7C5CFF]">
          <Icon className="h-6 w-6" />
        </div>
      )}
      <h3 className="text-base font-semibold">{title}</h3>
      {description && <p className="mt-1 max-w-md text-sm text-[var(--muted)]">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function ConfidenceBar({ label, confidence, isTop = false, rank }) {
  const pct = Math.max(0, Math.min(100, confidence * 100))
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-sm">
        <div className="flex items-center gap-2.5">
          {rank !== undefined && (
            <span className="font-num flex h-6 w-6 items-center justify-center rounded-md bg-[var(--surface-elevated)] text-xs text-[var(--muted)] border border-[var(--border)]">
              {rank}
            </span>
          )}
          <span className={`font-num text-base font-bold ${isTop ? 'gradient-text' : ''}`}>{label}</span>
        </div>
        <span className={`font-num text-xs font-semibold ${isTop ? 'text-[#22D3EE]' : 'text-[var(--muted)]'}`}>
          {pct.toFixed(1)}%
        </span>
      </div>
      <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--surface-elevated)] border border-[var(--border)]/60">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          className="h-full rounded-full"
          style={{
            background: isTop
              ? 'linear-gradient(90deg, #7C5CFF 0%, #22D3EE 100%)'
              : 'rgba(124, 92, 255, 0.52)',
          }}
        />
      </div>
    </div>
  )
}

export function ModeToggle({ value, onChange, options }) {
  return (
    <div className="inline-flex rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] p-1">
      {options.map((opt) => {
        const active = value === opt.value
        return (
          <button
            key={opt.value}
            type="button"
            onClick={() => onChange(opt.value)}
            className={`relative rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-all ${
              active
                ? 'gradient-btn shadow-sm'
                : 'text-[var(--muted)] hover:text-[var(--text)]'
            }`}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}
