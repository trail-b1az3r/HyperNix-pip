import { useState } from 'react'
import { SUBSYSTEMS, MODELS, QUICKSTART, GROUP_ORDER, subsystemGroup } from '../lib/data/subsystems'
import { CodeBlock } from '../components/ui'
import { LogoLockup } from '../components/Logo'
import { CreditsPage } from './Credits'

// Searchable, grouped replacement for the 40-card wall. Filtering happens on
// both the module name and its description so "quantize" finds `convert` too.
function SubsystemBrowser() {
  const [query, setQuery] = useState('')
  const [group, setGroup] = useState('All')

  const q = query.trim().toLowerCase()
  const matches = SUBSYSTEMS.filter(s => {
    if (group !== 'All' && subsystemGroup(s.name) !== group) return false
    if (!q) return true
    return s.name.toLowerCase().includes(q) || s.desc.toLowerCase().includes(q)
  })

  const groups = ['All', ...GROUP_ORDER]
  const countFor = g => g === 'All'
    ? SUBSYSTEMS.length
    : SUBSYSTEMS.filter(s => subsystemGroup(s.name) === g).length

  return (
    <div>
      <div style={{ display:'flex', flexWrap:'wrap', gap:8, alignItems:'center',
        justifyContent:'center', marginBottom:16 }}>
        {groups.map(g => (
          <button key={g} className="filter-chip" aria-pressed={group === g}
            onClick={() => setGroup(g)}>
            {g} <span style={{ opacity:0.6 }}>{countFor(g)}</span>
          </button>
        ))}
      </div>

      <div style={{ display:'flex', justifyContent:'center', marginBottom:8 }}>
        <input
          value={query}
          onChange={e => setQuery(e.target.value)}
          placeholder="Filter subsystems…"
          aria-label="Filter subsystems"
          style={{ width:'100%', maxWidth:380, background:'var(--surface-1)', border:'1px solid var(--border)',
            borderRadius:8, padding:'9px 13px', color:'var(--text)', fontSize:13,
            fontFamily:'var(--font-mono)', outline:'none' }}
        />
      </div>

      <div style={{ textAlign:'center', minHeight:22, marginBottom:10 }}>
        <span style={{ fontFamily:'var(--font-mono)', fontSize:11, color:'var(--text-faint)' }}>
          {matches.length} of {SUBSYSTEMS.length} modules
        </span>
      </div>

      <div style={{ borderBottom:'1px solid #171717' }}>
        {matches.map(s => (
          <div key={s.name} className="sub-row">
            <div style={{ minWidth:0 }}>
              <code style={{ fontSize:12.5, color:'var(--accent)', overflowWrap:'break-word',
                wordBreak:'break-word' }}>{s.name}</code>
              <div className="eyebrow" style={{ color:'var(--text-faint)', marginTop:5, fontSize:11 }}>
                {subsystemGroup(s.name)}
              </div>
            </div>
            <div style={{ fontSize:13, color:'var(--text-dim)', lineHeight:1.65, minWidth:0,
              overflowWrap:'break-word' }}>{s.desc}</div>
          </div>
        ))}
        {!matches.length && (
          <div style={{ padding:'36px 4px', textAlign:'center', color:'var(--text-faint)', fontSize:13,
            borderTop:'1px solid #171717' }}>
            Nothing matches “{query}”.
          </div>
        )}
      </div>
    </div>
  )
}

const REPO = 'https://github.com/trail-b1az3r/HyperNix-pip'

// The home page answers "what is this, how do I install it, and where do I
// go for the thing I came to do". Each task links straight to the page that
// does it, the way Material for MkDocs and the documentation guides it was
// redesigned from put the reader's goal first.
const TASKS = [
  { title: 'Train a model', desc: 'Build a model from a preset and train it on your own text.', doc: 'Model-Training-Guide' },
  { title: 'Download models', desc: 'Fetch models from Hugging Face by short name, repo or URL.', doc: 'Download' },
  { title: 'Quantize and export', desc: 'Convert to GGUF and pick a quant, in one command.', doc: 'Quantization' },
  { title: 'Run a GGUF', desc: 'Run, chat with and benchmark a GGUF on Strife, HyperNix’s own runtime.', doc: 'Strife' },
  { title: 'Serve models over HTTP', desc: 'Run the T1 API server and call it from your apps.', doc: 'T1-API' },
  { title: 'Use the desktop app', desc: 'Chat with local models in HyperNix Lab, with tools and a local API.', doc: 'HyperNix-Lab' },
  { title: 'Watch a training run', desc: 'tvtop-max shows loss, GPUs, power and the time left.', doc: 'TvTopMax' },
  { title: 'Choose an optimizer', desc: 'AdamW and the Pressure Cooker family, and when to use which.', doc: 'Optimizers' },
  { title: 'Look up a command', desc: 'Every hnx and hypernix command, with examples.', doc: 'CLI' },
]

function HomePage({ setPage, downloads, olderDownloads, totalDownloads, ghStats, version, changelogEntries }) {
  const latest = changelogEntries?.[0]
  const changes = latest
    ? (latest.changes?.length
        ? latest.changes.map(c => ({ tag: c.label || c.category, text: c.text }))
        : (latest.highlights || []).map(text => ({ tag: '', text })))
    : []
  return (
    <div className="home">
      <section className="home-intro">
        <div className="shell">
          <LogoLockup theme="dark" height={28} />
          <h1>Build, train and run language models on your own hardware</h1>
          <p className="home-lede">
            HyperNix is a Python package and a set of command-line tools for
            downloading, training, quantizing and serving models, from a laptop
            CPU or a GTX 1080 up.
          </p>
          <div className="home-install"><CodeBlock code="pip install hypernix" /></div>
          <div className="home-actions">
            <a className="btn btn-primary" href="#/docs">Read the documentation</a>
            <a className="btn" href="#quickstart">Quickstart</a>
            <a className="btn" href="#/api">API reference</a>
          </div>
          <p className="home-meta">
            Version {version} · Python 3.12 to 3.15 · HOS 2.0.1, Apache-2.0 or HOSUP 1.1 ·{' '}
            <a href={REPO} target="_blank" rel="noreferrer">GitHub</a> ·{' '}
            <a href="https://pypi.org/project/hypernix/" target="_blank" rel="noreferrer">PyPI</a>
          </p>
        </div>
      </section>

      <section className="home-section">
        <div className="shell">
          <h2>What do you want to do?</h2>
          <div className="task-grid">
            {TASKS.map(t => (
              <a key={t.doc} className="task-card" href={`#/docs/${t.doc}`}>
                <strong>{t.title}</strong>
                <span>{t.desc}</span>
              </a>
            ))}
          </div>
        </div>
      </section>

      <section className="home-section" id="quickstart">
        <div className="shell-narrow">
          <h2>Quickstart</h2>
          <ol className="steps">
            {QUICKSTART.map(q => (
              <li key={q.step}>
                <h3>{q.title}</h3>
                <p>{q.desc}</p>
                <CodeBlock code={q.code} />
              </li>
            ))}
          </ol>
        </div>
      </section>

      {latest && (
        <section className="home-section">
          {/* min(480px,100%) and not 480px. A bare minmax(480px,1fr) track
              cannot shrink below its minimum, so on a 375px phone the column
              stayed 480px wide and an overflow:hidden ancestor clipped the
              right third of the section instead of letting it scroll. */}
          <div className="shell" style={{ display:'grid', gap:32,
            gridTemplateColumns:'repeat(auto-fit,minmax(min(480px,100%),1fr))' }}>
            <div>
              <h2>Latest release</h2>
              <p className="release-line">
                <strong>{latest.version}</strong>
                {changelogEntries[0].patch != null && <span className="tag">patch {changelogEntries[0].patch}</span>}
                {latest.date && <span className="tabular">{latest.date}</span>}
              </p>
              <p className="home-text">{latest.summary}</p>
              <p className="home-links">
                <a href={`${REPO}/blob/main/wiki/Changelog.md`} target="_blank" rel="noreferrer">Full changelog</a>
                <a href={`${REPO}/blob/main/BROKEN.md`} target="_blank" rel="noreferrer">Breaking changes</a>
                <a href="#/docs/Roadmap">Roadmap</a>
                <button className="link-btn" onClick={() => setPage('stats')}>Release history</button>
              </p>
            </div>
            <ul className="change-list">
              {changes.slice(0, 6).map((c, i) => (
                <li key={`${i}-${c.text}`}>
                  {c.tag && <span className="tag">{c.tag}</span>}
                  <span>{c.text}</span>
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}

      <section className="home-section">
        <div className="shell">
          <h2>Supported model families</h2>
          <p className="home-text">
            Short names work in the command line and in Python. HyperNix&rsquo;s own
            models are in the{' '}
            <a href="https://huggingface.co/collections/ray0rf1re/hyper-nix-v0x" target="_blank" rel="noreferrer">Hugging Face collection</a>;
            its architectures are described under{' '}
            <a href="#/docs/Architectures">Architectures</a>.
          </p>
          <table className="family-table">
            <thead><tr><th>Family</th><th>Short names</th></tr></thead>
            <tbody>
              {MODELS.map(m => (
                <tr key={m.family}>
                  <td>{m.family}</td>
                  <td>{m.models.map(mod => <code key={mod}>{mod}</code>)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="home-section">
        <div style={{ maxWidth:960, margin:'0 auto' }}>
          <h2>All modules</h2>
          <p className="home-text">{SUBSYSTEMS.length} importable modules. Filter by stage, or search names and descriptions.</p>
          <SubsystemBrowser />
        </div>
      </section>

      <section className="home-section home-numbers">
        <div className="shell">
          <p>
            {downloads.last_week.toLocaleString()} downloads in the last week,{' '}
            {downloads.last_month.toLocaleString()} in the last month
            {totalDownloads > 0 ? `, ${totalDownloads.toLocaleString()} in all` : ''}
            {olderDownloads && olderDownloads.days > 0 && !totalDownloads
              ? ` (plus ${olderDownloads.total_downloads.toLocaleString()} from before the last 30 days)` : ''}
            {ghStats.stars ? ` · ${ghStats.stars.toLocaleString()} stars on GitHub` : ''}
            {' · '}<button className="link-btn" onClick={() => setPage('stats')}>More statistics</button>
          </p>
        </div>
      </section>

      {/* Home-only credits: intentionally not routed, linked, or shown in the global footer. */}
      <CreditsPage />
    </div>
  )
}


export { HomePage }
