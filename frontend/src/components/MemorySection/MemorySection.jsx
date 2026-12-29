import './MemorySection.css';

const FEATURES = [
  {
    code: '01',
    title: 'Preference Learning',
    desc: 'Uses Exponential Moving Average (EMA) to learn taste from ratings — boosting preferred genres and suppressing avoided ones.',
  },
  {
    code: '02',
    title: 'Conversation Context',
    desc: 'Tracks the 5 most recent queries and results to avoid repeating titles and sharpen follow-up recommendations.',
  },
  {
    code: '03',
    title: 'Privacy-First Storage',
    desc: 'Built-in retention policies, audit logs, and full GDPR-compliant account deletion controls.',
  },
  {
    code: '04',
    title: 'Personalization Weights',
    desc: 'Preferred genres receive a 1.5x boost and avoided genres a 0.3x multiplier during real-time ranking.',
  },
];

const BUBBLES = [
  'Action · 5/5',
  'Drama · 4/5',
  'Psychological · 5/5',
  'Romance · 3/5',
  'Sci-Fi · 4/5',
  'Horror · 2/5',
  'Fantasy · 5/5',
];

export default function MemorySection() {
  return (
    <section className="memory" id="memory">
      <div className="memory__content">
        <div className="memory__text">
          <p className="section-label">Personalization</p>
          <h2 className="section-title">
            Adapts to <span className="gradient-text">Your Taste</span>
          </h2>
          <p className="section-subtitle">
            When signed in, the engine maintains a lightweight preference profile
            that evolves alongside your searches and ratings.
          </p>

          <ul className="memory__features">
            {FEATURES.map((f) => (
              <li key={f.code} className="memory__feature">
                <div className="memory__feature-icon" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem', fontWeight: 700, color: 'var(--accent-orange-light)' }}>
                  {f.code}
                </div>
                <div>
                  <h4 className="memory__feature-title">{f.title}</h4>
                  <p className="memory__feature-desc">{f.desc}</p>
                </div>
              </li>
            ))}
          </ul>
        </div>

        <div className="memory__visual">
          <div className="memory__bubble-container">
            {BUBBLES.map((b, i) => (
              <div key={b} className={`memory__bubble memory__bubble--${i + 1}`}>
                {b}
              </div>
            ))}
            <div className="memory__brain" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', letterSpacing: '0.08em', fontWeight: 700 }}>
              PROFILE
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
