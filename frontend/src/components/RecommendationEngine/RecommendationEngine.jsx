import { useState, useEffect, useCallback, useRef } from 'react';
import { getRecommendations, getDiscoverCards } from '../../api';
import ResultCard from './ResultCard';
import './RecommendationEngine.css';

const ANIME_PLACEHOLDERS = [
  'Try "dark psychological anime like Death Note"...',
  'Try "action anime like Attack on Titan"...',
  'Try "cozy slice of life comedy anime"...',
  'Try "sci-fi time travel anime like Steins;Gate"...',
  'Try "sad anime like Your Lie in April"...',
  'Try "romance anime"...',
];

const MANGA_PLACEHOLDERS = [
  'Try "dark fantasy manga like Berserk"...',
  'Try "romance manga like Fruits Basket"...',
  'Try "dark psychological manga like Goodnight Punpun"...',
  'Try "seinen action manga"...',
  'Try "wholesome slice of life manga"...',
];

const HEADING_PROMPTS = [
  ['What are you in the ', 'mood for?'],
  ['What story should we ', 'find tonight?'],
  ['Ready for your next ', 'obsession?'],
  ["Tell us a vibe, we'll find ", 'the rest'],
  ['Craving something new to ', 'watch or read?'],
  ['Describe a world to ', 'dive into'],
  ["Pick a mood. Let's find a ", 'classic'],
  ['Which story is calling ', 'you today?'],
];

const HISTORY_KEY = 'zesty_recent_searches';
const SKELETON_COUNT = 10;

function readSearchHistory() {
  try {
    const raw = window.localStorage.getItem(HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveSearchHistory(query, mediaType) {
  try {
    const existing = readSearchHistory().filter(
      (item) => item.query.toLowerCase() !== query.toLowerCase()
    );
    const next = [{ query, mediaType, ts: Date.now() }, ...existing].slice(0, 10);
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota issues
  }
}

export default function RecommendationEngine({ onOpenTrace }) {
  const [headingPrompt] = useState(
    () => HEADING_PROMPTS[Math.floor(Math.random() * HEADING_PROMPTS.length)]
  );
  const [query, setQuery] = useState('');
  const [activeQuery, setActiveQuery] = useState('');
  const [mediaType, setMediaType] = useState('anime');
  const [placeholderIdx, setPlaceholderIdx] = useState(0);
  const [isLoading, setIsLoading] = useState(false);
  const [isLoadingMore, setIsLoadingMore] = useState(false);
  const [results, setResults] = useState(null);
  const [hasMore, setHasMore] = useState(false);
  const [currentPage, setCurrentPage] = useState(0);
  const [reasoningTrace, setReasoningTrace] = useState([]);
  const [refinementCount, setRefinementCount] = useState(0);
  const [notice, setNotice] = useState('');
  const [sectionLabel, setSectionLabel] = useState('');
  const [isAutoFeed, setIsAutoFeed] = useState(true);
  const [autoMode, setAutoMode] = useState('popular'); // 'popular' | 'history'
  const [error, setError] = useState('');
  const hasSearchedRef = useRef(false);

  const placeholders = mediaType === 'manga' ? MANGA_PLACEHOLDERS : ANIME_PLACEHOLDERS;

  useEffect(() => {
    setPlaceholderIdx(0);
  }, [mediaType]);

  useEffect(() => {
    const id = window.setInterval(() => {
      setPlaceholderIdx((prev) => (prev + 1) % placeholders.length);
    }, 3000);
    return () => window.clearInterval(id);
  }, [placeholders.length]);

  const buildFullQuery = (q, type = mediaType) => {
    const lc = q.toLowerCase();
    if (!lc.includes('anime') && !lc.includes('manga')) {
      return `${q} ${type}`;
    }
    return q;
  };

  // Load initial recommendations automatically based on user history (or popular picks)
  const loadInitialFeed = useCallback(async (type) => {
    const history = readSearchHistory();
    const matchForType = history.find((h) => h.mediaType === type) || history[0];

    setError('');
    setNotice('');
    setIsLoading(true);
    setCurrentPage(0);
    setIsAutoFeed(true);

    try {
      if (matchForType?.query) {
        const feedQuery = buildFullQuery(matchForType.query, matchForType.mediaType || type);
        const data = await getRecommendations(feedQuery, 0);
        setResults(data.results || []);
        setHasMore(data.has_more ?? false);
        setReasoningTrace(data.reasoning_trace || []);
        setRefinementCount(data.refinement_count || 0);
        setActiveQuery(feedQuery);
        setAutoMode('history');
        setSectionLabel(`Picked from your recent interest in "${matchForType.query}"`);
      } else {
        const data = await getDiscoverCards({ mediaType: type, limit: 24 });
        const mapped = (data.cards || []).map((c) => ({
          title: c.title,
          title_english: c.title_english,
          image: c.image,
          synopsis: c.synopsis || 'Synopsis unavailable.',
          score: c.score || 0,
          genres: c.genres || [],
          similarity_score: null,
          url: c.url,
          mal_id: c.mal_id,
          format: c.format,
          year: c.year,
        }));
        setResults(mapped);
        setHasMore(true);
        setReasoningTrace([]);
        setRefinementCount(0);
        setActiveQuery('');
        setAutoMode('popular');
        setSectionLabel(type === 'manga' ? 'Popular manga to explore' : 'Popular anime to explore');
      }
    } catch {
      // Fail quietly on first paint if backend is still starting up
      setResults([]);
      setHasMore(false);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!hasSearchedRef.current) {
      loadInitialFeed(mediaType);
    }
  }, [mediaType, loadInitialFeed]);

  const handleSearch = async (searchQuery) => {
    const q = (searchQuery || query).trim();
    if (!q) return;

    const fullQuery = buildFullQuery(q);
    hasSearchedRef.current = true;
    saveSearchHistory(q, mediaType);

    setError('');
    setNotice('');
    setResults(null);
    setHasMore(false);
    setCurrentPage(0);
    setActiveQuery(fullQuery);
    setIsAutoFeed(false);
    setAutoMode('popular');
    setSectionLabel('');
    setIsLoading(true);

    try {
      const data = await getRecommendations(fullQuery, 0);
      setReasoningTrace(data.reasoning_trace || []);
      setRefinementCount(data.refinement_count || 0);
      setNotice(data.notice || '');
      setResults(data.results || []);
      setHasMore(data.has_more ?? false);
      setCurrentPage(0);
    } catch (err) {
      setError(err.message || 'Something went wrong. Please try again in a moment.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleLoadMore = async () => {
    if (isLoadingMore) return;
    setIsLoadingMore(true);
    setError('');

    try {
      if (isAutoFeed && autoMode === 'popular') {
        const exclude = (results || [])
          .filter((r) => r.mal_id)
          .map((r) => `${mediaType}:${r.mal_id}`);
        const data = await getDiscoverCards({ mediaType, limit: 24, exclude });
        const mapped = (data.cards || []).map((c) => ({
          title: c.title,
          title_english: c.title_english,
          image: c.image,
          synopsis: c.synopsis || 'Synopsis unavailable.',
          score: c.score || 0,
          genres: c.genres || [],
          similarity_score: null,
          url: c.url,
          mal_id: c.mal_id,
          format: c.format,
          year: c.year,
        }));
        setResults((prev) => [...(prev || []), ...mapped]);
        setHasMore(mapped.length > 0);
      } else {
        if (!activeQuery) return;
        const nextPage = currentPage + 1;
        const data = await getRecommendations(activeQuery, nextPage);
        setResults((prev) => [...(prev || []), ...(data.results || [])]);
        setHasMore(data.has_more ?? false);
        setCurrentPage(nextPage);
      }
    } catch (err) {
      setError(err.message || 'Failed to load more results.');
    } finally {
      setIsLoadingMore(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter') handleSearch();
  };

  return (
    <section className="rec-engine" id="recommend">
      <div className="rec-engine__header">
        <p className="section-label">Search &amp; Discover</p>
        <h2 className="rec-engine__heading">
          {headingPrompt[0]}
          <span className="gradient-text">{headingPrompt[1]}</span>
        </h2>
      </div>

      {/* ── Search Controls ───────────────────────────────────────────── */}
      <div className="rec-engine__search">
        <div className="rec-engine__toggle" role="group" aria-label="Media type">
          <button
            className={`rec-engine__toggle-btn ${mediaType === 'anime' ? 'active' : ''}`}
            onClick={() => setMediaType('anime')}
            type="button"
          >
            Anime
          </button>
          <button
            className={`rec-engine__toggle-btn ${mediaType === 'manga' ? 'active' : ''}`}
            onClick={() => setMediaType('manga')}
            type="button"
          >
            Manga
          </button>
        </div>

        <div className="rec-engine__input-wrap">
          <svg
            className="rec-engine__search-icon"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="11" cy="11" r="8" />
            <line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          <input
            className="rec-engine__input"
            type="text"
            placeholder={placeholders[placeholderIdx]}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
          />
          <button
            className="rec-engine__search-btn"
            onClick={() => handleSearch()}
            disabled={isLoading || !query.trim()}
            type="button"
          >
            {isLoading ? 'Searching...' : 'Recommend'}
          </button>
        </div>
      </div>

      {error && <div className="rec-engine__error" role="alert">{error}</div>}

      {/* ── Loading Skeleton ──────────────────────────────────────────── */}
      {isLoading && (
        <div className="rec-engine__loading" aria-busy="true" aria-label="Loading recommendations">
          <div className="rec-engine__loading-bar">
            <span className="rec-engine__spinner" />
            <span>Finding recommendations...</span>
          </div>
          <div className="rec-engine__results">
            {Array.from({ length: SKELETON_COUNT }).map((_, i) => (
              <div key={i} className="result-skeleton">
                <div className="result-skeleton__img" />
                <div className="result-skeleton__body">
                  <div className="result-skeleton__line result-skeleton__line--title" />
                  <div className="result-skeleton__line result-skeleton__line--short" />
                  <div className="result-skeleton__line" />
                  <div className="result-skeleton__line" />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Friendly notice (title not found yet) ─────────────────────── */}
      {notice && !isLoading && (
        <div className="rec-engine__notice" role="status">
          <svg
            className="rec-engine__notice-icon"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="12" cy="12" r="10" />
            <line x1="12" y1="16" x2="12" y2="12" />
            <line x1="12" y1="8" x2="12.01" y2="8" />
          </svg>
          <span>{notice}</span>
        </div>
      )}

      {/* ── Results (5 per row; 24 items + "..." tile completing 5x5) ─── */}
      {results && !isLoading && results.length > 0 && (
        <>
          <div className="rec-engine__meta">
            <span className="rec-engine__meta-text">
              {sectionLabel ? (
                <><strong>{sectionLabel}</strong> · {results.length} titles</>
              ) : (
                <>
                  Showing <strong>{results.length}</strong> recommendations
                  {refinementCount > 0 ? ` · ${refinementCount} refinement${refinementCount > 1 ? 's' : ''}` : ''}
                </>
              )}
            </span>
            {reasoningTrace.length > 0 && (
              <button
                className="rec-engine__trace-link"
                onClick={() => onOpenTrace(reasoningTrace, refinementCount)}
                type="button"
              >
                Why these picks?
              </button>
            )}
          </div>

          <div className="rec-engine__results">
            {results.map((item, i) => (
              <ResultCard
                key={`${item.mal_id || item.title}-${i}`}
                item={item}
                index={i}
                onWhyClick={() => onOpenTrace(reasoningTrace, refinementCount)}
              />
            ))}

            {hasMore && (
              <button
                type="button"
                className="rec-engine__more-tile"
                onClick={handleLoadMore}
                disabled={isLoadingMore}
                aria-label="More recommendations available — load more"
              >
                <span className={`rec-engine__more-dots ${isLoadingMore ? 'loading' : ''}`} aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </span>
                <span className="rec-engine__more-label">
                  {isLoadingMore ? 'Loading...' : 'More picks'}
                </span>
              </button>
            )}
          </div>

          {hasMore && (
            <div className="rec-engine__load-more">
              <button
                className="rec-engine__load-more-btn"
                onClick={handleLoadMore}
                disabled={isLoadingMore}
                type="button"
              >
                {isLoadingMore ? 'Loading...' : 'Load more'}
              </button>
            </div>
          )}
        </>
      )}

      {results && !isLoading && results.length === 0 && (
        <div className="rec-engine__error">
          No matching titles found. Try a broader query.
        </div>
      )}
    </section>
  );
}
