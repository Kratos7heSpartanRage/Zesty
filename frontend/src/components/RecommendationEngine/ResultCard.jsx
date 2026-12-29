import { useState } from 'react';
import './ResultCard.css';

function formatLabel(fmt) {
  if (!fmt) return '';
  const map = {
    tv: 'TV',
    ova: 'OVA',
    ona: 'ONA',
    movie: 'Movie',
    special: 'Special',
    music: 'Music',
    manga: 'Manga',
    manhwa: 'Manhwa',
    manhua: 'Manhua',
    light_novel: 'Light Novel',
    novel: 'Novel',
    one_shot: 'One-shot',
    doujinshi: 'Doujinshi',
  };
  return map[fmt.toLowerCase()] || fmt.toUpperCase();
}

export default function ResultCard({ item, index, onWhyClick }) {
  const [expanded, setExpanded] = useState(false);
  const [imgError, setImgError] = useState(false);

  const hasImage =
    item.image && item.image !== '' && !item.image.includes('null') && !imgError;

  // Prefer English title when available so titles are immediately recognizable
  const displayTitle = item.title_english || item.title;
  const showAltTitle =
    item.title_english &&
    item.title &&
    item.title_english.trim().toLowerCase() !== item.title.trim().toLowerCase();

  const synopsis = (item.synopsis || '').trim();
  const hasSynopsis = synopsis.length > 0 && synopsis.toLowerCase() !== 'no synopsis available.';
  const isLong = synopsis.length > 130;

  const metaParts = [formatLabel(item.format), item.year].filter(Boolean);

  return (
    <article
      className="result-card"
      style={{ animationDelay: `${Math.min(index % 10, 8) * 0.03}s` }}
    >
      {/* ── Poster Cover ────────────────────────────────────────────── */}
      <div className="result-card__image-wrap">
        {hasImage ? (
          <img
            className="result-card__image"
            src={item.image}
            alt={displayTitle}
            loading="lazy"
            onError={() => setImgError(true)}
          />
        ) : (
          <div className="result-card__no-image">No Cover</div>
        )}
        <div className="result-card__image-gradient" />

        {item.similarity_score != null && (
          <span className="result-card__similarity">
            {Math.round(item.similarity_score * 100)}%
          </span>
        )}
        {item.score > 0 && (
          <span className="result-card__score">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2l2.9 6.26L22 9.27l-5 4.87L18.18 21 12 17.77 5.82 21 7 14.14 2 9.27l7.1-1.01L12 2z" />
            </svg>
            {item.score.toFixed(1)}
          </span>
        )}
      </div>

      {/* ── Card Body ───────────────────────────────────────────────── */}
      <div className="result-card__body">
        <div className="result-card__title-block">
          <h3 className="result-card__title" title={displayTitle}>
            {displayTitle}
          </h3>
          {showAltTitle && (
            <p className="result-card__subtitle" title={item.title}>
              {item.title}
            </p>
          )}
        </div>

        {metaParts.length > 0 && (
          <p className="result-card__meta">{metaParts.join(' · ')}</p>
        )}

        {item.genres?.length > 0 && (
          <div className="result-card__genres">
            {item.genres.slice(0, 3).map((g) => (
              <span key={g} className="result-card__genre-pill">{g}</span>
            ))}
          </div>
        )}

        <div className="result-card__synopsis-wrap">
          <p className={`result-card__synopsis ${expanded ? 'expanded' : ''} ${!hasSynopsis ? 'muted' : ''}`}>
            {hasSynopsis ? synopsis : 'Synopsis unavailable.'}
          </p>
          {hasSynopsis && isLong && (
            <button
              className="result-card__expand-btn"
              onClick={() => setExpanded((v) => !v)}
              type="button"
            >
              {expanded ? 'Show less' : 'Read more'}
            </button>
          )}
        </div>

        {/* ── Card Actions (pinned bottom for uniform 5-col alignment) ─ */}
        <div className="result-card__actions">
          {item.url ? (
            <a
              className="result-card__mal-link"
              href={item.url}
              target="_blank"
              rel="noopener noreferrer"
              title="Open on MyAnimeList"
            >
              <span>MAL</span>
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
                <polyline points="15 3 21 3 21 9" />
                <line x1="10" y1="14" x2="21" y2="3" />
              </svg>
            </a>
          ) : (
            <span />
          )}

          <button className="result-card__why-btn" onClick={onWhyClick} type="button">
            Why this pick
          </button>
        </div>
      </div>
    </article>
  );
}
