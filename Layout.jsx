import React, { useState } from 'react'
import {
  LayoutDashboard,
  PenTool,
  Upload,
  Type,
  BarChart3,
  Eye,
  History,
  Info,
  Menu,
  X,
  Sun,
  Moon,
  ChevronLeft,
  ChevronRight,
  Sparkles,
} from 'lucide-react'

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', label: 'Live Recognition', icon: PenTool },
  { id: 'upload', label: 'Upload Image', icon: Upload },
  { id: 'word', label: 'Word Reader', icon: Type },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'explain', label: 'Explainability', icon: Eye },
  { id: 'history', label: 'History', icon: History },
  { id: 'about', label: 'About', icon: Info },
]

export default function Layout({
  activePage,
  onNavigate,
  darkMode,
  onToggleTheme,
  health,
  children,
}) {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)

  const apiOnline = health?.status === 'ok'

  const handleNav = (id) => {
    onNavigate(id)
    setMobileOpen(false)
  }

  return (
    <div className="flex min-h-screen w-full bg-[var(--bg)] text-[var(--text)]">
      {/* Mobile backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/50 backdrop-blur-sm lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex flex-col border-r border-[var(--border)] bg-[var(--surface)] transition-all duration-200 lg:sticky lg:top-0 lg:h-screen ${
          collapsed ? 'lg:w-20' : 'lg:w-64'
        } ${mobileOpen ? 'w-64 translate-x-0' : 'w-64 -translate-x-full lg:translate-x-0'}`}
      >
        {/* Brand */}
        <div className="flex h-16 items-center justify-between border-b border-[var(--border)] px-4">
          <div className="flex items-center gap-3 overflow-hidden">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl gradient-btn">
              <Sparkles className="h-5 w-5 text-white" />
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="truncate text-sm font-bold tracking-tight">GlyphVision AI</div>
                <div className="truncate text-[10px] font-medium uppercase tracking-widest text-[var(--muted)]">
                  CodeAlpha Task 3
                </div>
              </div>
            )}
          </div>
          <button
            onClick={() => setMobileOpen(false)}
            className="rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--surface-elevated)] lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation links */}
        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = activePage === item.id
            return (
              <button
                key={item.id}
                onClick={() => handleNav(item.id)}
                title={collapsed ? item.label : undefined}
                className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                  active
                    ? 'bg-gradient-to-r from-[#7C5CFF]/20 to-[#22D3EE]/10 text-[var(--text)] border border-[#7C5CFF]/40 shadow-sm'
                    : 'border border-transparent text-[var(--muted)] hover:bg-[var(--surface-elevated)] hover:text-[var(--text)]'
                } ${collapsed ? 'lg:justify-center lg:px-0' : ''}`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 transition-colors ${
                    active ? 'text-[#22D3EE]' : 'text-[var(--muted)] group-hover:text-[var(--text)]'
                  }`}
                />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            )
          })}
        </nav>

        {/* Bottom controls */}
        <div className="space-y-2 border-t border-[var(--border)] p-3">
          {/* API status pill */}
          <div
            className={`flex items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-xs ${
              collapsed ? 'lg:justify-center lg:px-0' : ''
            }`}
          >
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                apiOnline ? 'bg-[#34D399] shadow-[0_0_8px_#34D399]' : 'bg-[#FB7185]'
              }`}
            />
            {!collapsed && (
              <span className="truncate text-[var(--muted)]">
                {apiOnline ? `API Online · ${String(health.device).toUpperCase()}` : 'API Offline'}
              </span>
            )}
          </div>

          <div className={`flex items-center gap-2 ${collapsed ? 'lg:flex-col' : ''}`}>
            <button
              onClick={onToggleTheme}
              title={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
              className="flex flex-1 items-center justify-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] px-3 py-2 text-xs font-medium text-[var(--muted)] transition hover:border-[#7C5CFF]/50 hover:text-[var(--text)]"
            >
              {darkMode ? <Sun className="h-4 w-4 text-[#FBBF24]" /> : <Moon className="h-4 w-4 text-[#7C5CFF]" />}
              {!collapsed && <span>{darkMode ? 'Light' : 'Dark'}</span>}
            </button>

            <button
              onClick={() => setCollapsed((v) => !v)}
              title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              className="hidden items-center justify-center rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)] p-2 text-[var(--muted)] transition hover:border-[#7C5CFF]/50 hover:text-[var(--text)] lg:flex"
            >
              {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Mobile topbar */}
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)]/90 px-4 backdrop-blur-md lg:hidden">
          <button
            onClick={() => setMobileOpen(true)}
            className="rounded-lg p-2 text-[var(--muted)] hover:bg-[var(--surface-elevated)]"
            aria-label="Open navigation"
          >
            <Menu className="h-5 w-5" />
          </button>
          <span className="text-sm font-bold gradient-text">GlyphVision AI</span>
          <button
            onClick={onToggleTheme}
            className="rounded-lg p-2 text-[var(--muted)] hover:bg-[var(--surface-elevated)]"
            aria-label="Toggle theme"
          >
            {darkMode ? <Sun className="h-4 w-4 text-[#FBBF24]" /> : <Moon className="h-4 w-4 text-[#7C5CFF]" />}
          </button>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6 lg:p-8">{children}</main>
      </div>
    </div>
  )
}
