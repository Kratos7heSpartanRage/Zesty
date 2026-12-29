import { useState, useEffect, useRef } from 'react';
import './CTAFooter.css';

const STATS = [
  { value: 26783, suffix: '', label: 'Indexed Titles', color: 'violet' },
  { value: 7, suffix: '', label: 'Pipeline Nodes', color: 'cyan' },
  { value: 5, suffix: '', label: 'Ranking Signals', color: 'pink' },
  { value: 24, suffix: '', label: 'Results Per Page', color: 'gold' },
];

const TECH = ['FastAPI', 'LangGraph', 'Sentence-BERT', 'React', 'Google OAuth', 'JWT RS256'];

function useCountUp(target, duration = 1200) {
  const [count, setCount] = useState(0);
  const ref = useRef(null);

  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          const start = performance.now();
          const animate = (now) => {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            setCount(Math.floor(eased * target));
            if (progress < 1) requestAnimationFrame(animate);
          };
          requestAnimationFrame(animate);
          observer.disconnect();
        }
      },
      { threshold: 0.4 }
    );

    if (ref.current) observer.observe(ref.current);
    return () => observer.disconnect();
  }, [target, duration]);

  return [count, ref];
}

function StatItem({ value, suffix, label, color }) {
  const [count, ref] = useCountUp(value);
  return (
    <div className="cta-footer__stat" ref={ref}>
      <div className={`cta-footer__stat-value cta-footer__stat-value--${color}`}>
        {count.toLocaleString()}{suffix}
      </div>
      <div className="cta-footer__stat-label">{label}</div>
    </div>
  );
}

export default function CTAFooter({ onStartDiscovering }) {
  return (
    <footer className="cta-footer" id="footer">
      <div className="cta-footer__stats">
        {STATS.map((s) => (
          <StatItem key={s.label} {...s} />
        ))}
      </div>

      <div className="cta-footer__cta">
        <h2>
          Ready to explore <span className="gradient-text">your next favorite</span>?
        </h2>
        <p>Describe what you want to watch or read and browse tailored picks.</p>
        <button className="btn-primary" onClick={onStartDiscovering} type="button">
          Open Discover
        </button>
      </div>

      <div className="cta-footer__bottom">
        <span className="cta-footer__brand">
          <span className="gradient-text">Zesty</span> Recommender
        </span>
        <div className="cta-footer__tech">
          {TECH.map((t) => (
            <span key={t} className="cta-footer__tech-badge">{t}</span>
          ))}
        </div>
      </div>
    </footer>
  );
}
