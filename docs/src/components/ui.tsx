import { useState } from 'react'

export function CopyButton({ text }) {
  const [copied, setCopied] = useState(false)
  return (
    <button
      onClick={() => { navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1500) }}
      className="press-btn copy-btn"
      aria-label={copied ? 'Copied to clipboard' : 'Copy to clipboard'}
      style={{ position:'absolute', top:8, right:8, background:'var(--surface-2)', border:'1px solid var(--border)',
        borderRadius:4, color: copied ? 'var(--ok)' : 'var(--text-dim)', padding:'3px 8px', fontSize:11,
        cursor:'pointer', fontFamily:'var(--font-mono)',
        borderColor: copied ? 'var(--ok-border)' : 'var(--border)' }}>
      {copied ? '✓' : 'copy'}
    </button>
  )
}

// Numbers are shown as they are: a figure that counts up from zero on
// every visit reads as decoration, and is wrong while it moves.
export function CountUp({ value }) {
  return <>{(value ?? 0).toLocaleString()}</>
}

export function CodeBlock({ code }) {
  return (
    <div style={{ position:'relative', background:'var(--surface-1)', border:'1px solid var(--border)',
      borderRadius:6, padding:'12px 52px 12px 14px', margin:'8px 0' }}>
      <pre style={{ margin:0, fontSize:13, color:'var(--accent)', fontFamily:'var(--font-mono)',
        overflowX:'auto', whiteSpace:'pre-wrap', wordBreak:'break-all' }}>
        <span style={{ color:'var(--text-faint)' }}>$ </span>{code}
      </pre>
      <CopyButton text={code} />
    </div>
  )
}

// Page-level header for the non-home routes.
export function PageHeading({ kicker, title, lede }) {
  return (
    <div style={{ marginBottom:30 }}>
      {kicker && <div className="eyebrow" style={{ color:'var(--text-muted)', marginBottom:8 }}>{kicker}</div>}
      <h1 style={{ fontSize:'clamp(28px,4vw,38px)', fontWeight:800,
        color:'var(--text)', margin:'0 0 10px', letterSpacing:'-0.02em' }}>{title}</h1>
      {lede && (
        <p style={{ color:'var(--text-dim)', margin:0, fontSize:15, lineHeight:1.65,
          maxWidth:'62ch' }}>{lede}</p>
      )}
    </div>
  )
}

// Shared section header: a small label, the title, an optional lede.
export function SectionHeading({ kicker, title, lede, align = 'center', children }) {
  const centered = align === 'center'
  return (
    <div style={{ textAlign: centered ? 'center' : 'left', marginBottom:36,
      maxWidth: centered ? 620 : undefined, marginLeft: centered ? 'auto' : undefined,
      marginRight: centered ? 'auto' : undefined }}>
      {kicker && (
        <div className="eyebrow" style={{ color:'var(--text-muted)', marginBottom:8 }}>{kicker}</div>
      )}
      <h2 style={{ fontSize:'clamp(22px,3vw,28px)', fontWeight:700, color:'var(--text)',
        margin:0, letterSpacing:'-0.02em' }}>{title}</h2>
      {lede && (
        <p style={{ color:'var(--text-dim)', margin:'12px 0 0', fontSize:15, lineHeight:1.65 }}>{lede}</p>
      )}
      {children}
    </div>
  )
}
