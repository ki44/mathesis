import type React from 'react'

export function ctxMenuStyle(x: number, y: number): React.CSSProperties {
  const maxX = typeof window !== 'undefined' ? Math.max(8, window.innerWidth - 180) : x
  const maxY = typeof window !== 'undefined' ? Math.max(8, window.innerHeight - 260) : y
  return {
    position: 'fixed',
    top: Math.min(y, maxY),
    left: Math.min(x, maxX),
    background: 'var(--bg-3)',
    border: '1px solid var(--border-2)',
    borderRadius: 4,
    zIndex: 1000,
    minWidth: 160,
    boxShadow: '0 4px 12px rgba(0,0,0,0.4)',
    overflow: 'hidden',
    padding: '4px 0',
    fontSize: 13,
  }
}
