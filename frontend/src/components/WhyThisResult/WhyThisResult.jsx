import { useEffect } from 'react';
import './WhyThisResult.css';

export default function WhyThisResult({ isOpen, onClose, trace = [], refinementCount = 0 }) {
  useEffect(() => {
    document.body.style.overflow = isOpen ? 'hidden' : '';
    return () => { document.body.style.overflow = ''; };
  }, [isOpen]);

  useEffect(() => {
    const handler = (e) => { if (e.key === 'Escape') onClose(); };
    if (isOpen) window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [isOpen, onClose]);

  const formatTrace = (text) => {
    return text.replace(
      /\[([a-z_]+)\]/g,
      '<span class="drawer__trace-node">[$1]</span>'
    );
  };

  return (
    <>
      <div
        className={`drawer-overlay ${isOpen ? 'open' : ''}`}
        onClick={onClose}
      />

      <aside className={`drawer ${isOpen ? 'open' : ''}`} aria-label="Reasoning trace">
        <div className="drawer__header">
          <h2 className="drawer__title">Why These Picks</h2>
          <button className="drawer__close" onClick={onClose} type="button" aria-label="Close">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>

        <div className="drawer__body">
          {refinementCount > 0 && (
            <div className="drawer__refinement">
              {refinementCount} refinement cycle{refinementCount > 1 ? 's' : ''} applied
            </div>
          )}

          {trace.length > 0 ? (
            <div className="drawer__trace-list">
              {trace.map((step, i) => (
                <div key={i} className="drawer__trace-step">
                  <span className="drawer__trace-num">{i + 1}</span>
                  <span dangerouslySetInnerHTML={{ __html: formatTrace(step) }} />
                </div>
              ))}
            </div>
          ) : (
            <div className="drawer__empty">
              No reasoning trace available yet.<br />
              Run a search first to inspect each step.
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
