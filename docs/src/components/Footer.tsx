import { LogoMark } from './Logo'

const PAGE_LABELS = { home:'Home', docs:'Docs', api:'API', 'api-deep':'API Deep', 't1-api':'T1 API', learn:'Learn', stats:'Stats', about:'About', security:'Security' }

export function Footer({ page, setPage, version, pages }) {
  return (
    <footer style={{ borderTop: '1px solid var(--surface-2)', padding: '40px var(--space-gutter) 34px',
      marginTop: 40 }}>
      <div className="shell" style={{ display: 'flex', flexWrap: 'wrap', gap: 24,
        alignItems: 'flex-start', justifyContent: 'space-between' }}>
        <div style={{ minWidth: 220 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 9, marginBottom: 9 }}>
            <LogoMark theme="dark" size={20} />
            <span style={{ color: 'var(--text-faint)', fontSize: 13, fontWeight: 600 }}>hypernix</span>
          </div>
          <div style={{ color: 'var(--text-faint)', fontSize: 11.5, lineHeight: 1.7 }}>
            v{version} — HOS-2.0.1 / Apache-2.0 / HOSUP-1.1 (multi-license)<br/>
            Built for Pascal-class and newer consumer GPUs.
            {/* The hidden way to the security scan: invisible until hovered
                or reached with Tab, and named for screen readers. */}
            <button onClick={() => setPage('security')} className="hidden-door"
              aria-label="Security scan" title="Security scan"
              style={{ background: 'none', border: 'none', padding: '0 0 0 6px', cursor: 'pointer',
                color: 'var(--text-faint)', verticalAlign: 'middle', lineHeight: 0 }}>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6l8-3z" />
              </svg>
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 44, flexWrap: 'wrap' }}>
          <div>
            <div className="eyebrow" style={{ color: 'var(--text-faint)', marginBottom: 11, fontSize: 11 }}>
              Project
            </div>
            {[['PyPI', 'https://pypi.org/project/hypernix/'],
              ['GitHub', 'https://github.com/trail-b1az3r/hypernix-pip'],
              ['HuggingFace', 'https://huggingface.co/ray0rf1re']].map(([l, h]) => (
              <a key={l} href={h} target="_blank" rel="noreferrer"
                className="underline-grow footer-link"
                style={{ color: 'var(--text-faint)', fontSize: 12.5, textDecoration: 'none',
                  display: 'block', marginBottom: 7, width: 'fit-content' }}>{l} ↗</a>
            ))}
          </div>
          <div>
            <div className="eyebrow" style={{ color: 'var(--text-faint)', marginBottom: 11, fontSize: 11 }}>
              Site
            </div>
            {pages.filter(pp => pp !== page).slice(0, 4).map(pp => (
              <button key={pp} onClick={() => setPage(pp)}
                className="underline-grow footer-link"
                style={{ background: 'none', border: 'none', padding: 0, cursor: 'pointer',
                  color: 'var(--text-faint)', fontSize: 12.5, display: 'block', marginBottom: 7,
                  fontFamily: 'inherit', textTransform: 'capitalize' }}>{pp}</button>
            ))}
          </div>
        </div>
      </div>
    </footer>
  )
}
