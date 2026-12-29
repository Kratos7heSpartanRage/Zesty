import { useEffect, useRef, useState, useCallback } from 'react';
import { getDiscoverCards } from '../../api';
import './Hero.css';

const FALLBACK_CARDS = [
  {
    key: 'anime:16498',
    media_type: 'anime',
    title: 'Shingeki no Kyojin',
    title_english: 'Attack on Titan',
    format: 'tv',
    year: 2013,
    score: 8.54,
    genres: ['action', 'drama', 'suspense'],
    image: 'https://cdn.myanimelist.net/images/anime/10/47347l.jpg',
    url: 'https://myanimelist.net/anime/16498',
  },
  {
    key: 'anime:9253',
    media_type: 'anime',
    title: 'Steins;Gate',
    title_english: 'Steins;Gate',
    format: 'tv',
    year: 2011,
    score: 9.07,
    genres: ['sci-fi', 'drama', 'suspense'],
    image: 'https://cdn.myanimelist.net/images/anime/5/73199l.jpg',
    url: 'https://myanimelist.net/anime/9253',
  },
  {
    key: 'manga:2',
    media_type: 'manga',
    title: 'Berserk',
    title_english: 'Berserk',
    format: 'manga',
    year: 1989,
    score: 9.47,
    genres: ['action', 'fantasy', 'horror'],
    image: 'https://cdn.myanimelist.net/images/manga/1/157897l.jpg',
    url: 'https://myanimelist.net/manga/2',
  },
  {
    key: 'anime:1535',
    media_type: 'anime',
    title: 'Death Note',
    title_english: 'Death Note',
    format: 'tv',
    year: 2006,
    score: 8.62,
    genres: ['supernatural', 'suspense', 'psychological'],
    image: 'https://cdn.myanimelist.net/images/anime/9/9453l.jpg',
    url: 'https://myanimelist.net/anime/1535',
  },
];

const SWIPE_THRESHOLD = 72;

function preloadImage(url) {
  return new Promise((resolve) => {
    if (!url || !url.startsWith('http')) {
      resolve(false);
      return;
    }
    const img = new Image();
    const timer = window.setTimeout(() => resolve(false), 6000);
    img.onload = () => {
      window.clearTimeout(timer);
      resolve(img.naturalWidth > 40 && img.naturalHeight > 40);
    };
    img.onerror = () => {
      window.clearTimeout(timer);
      resolve(false);
    };
    img.src = url;
  });
}

function CardBody({ card, showMal }) {
  const title = card.title_english || card.title;
  const fmt = (card.format || card.media_type || '').toUpperCase();
  return (
    <>
      <img
        src={card.image}
        alt={title}
        className="hero__card-img"
        draggable="false"
        decoding="sync"
        loading="eager"
      />
      {card.score > 0 && (
        <span className="hero__card-score">
          <svg viewBox="0 0 24 24" fill="currentColor" width="11" height="11" aria-hidden="true">
            <path d="M12 2l2.9 6.26L22 9.27l-5 4.87L18.18 21 12 17.77 5.82 21 7 14.14 2 9.27l7.1-1.01L12 2z" />
          </svg>
          {Number(card.score).toFixed(1)}
        </span>
      )}
      {card.url && showMal && (
        <a
          className="hero__card-mal"
          href={card.url}
          target="_blank"
          rel="noopener noreferrer"
          title="Open on MyAnimeList"
        >
          MAL
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" width="10" height="10" aria-hidden="true">
            <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
            <polyline points="15 3 21 3 21 9" />
            <line x1="10" y1="14" x2="21" y2="3" />
          </svg>
        </a>
      )}
      <div className="hero__card-inner">
        <span className="hero__card-format">
          {fmt}{card.year ? ` · ${card.year}` : ''}
        </span>
        <h3 className="hero__card-title">{title}</h3>
        <div className="hero__card-genre">
          {(card.genres || []).slice(0, 3).map((g) => (
            <span key={g} className="hero__card-pill">{g}</span>
          ))}
        </div>
      </div>
    </>
  );
}

/**
 * Endless swipeable deck with rock-solid drag left/right using window pointer
 * tracking + ref-backed deltas + CSS ghost flyouts starting from exact release offset.
 */
export default function Hero({ onExplore }) {
  const [deck, setDeck] = useState(FALLBACK_CARDS);
  const [activeIndex, setActiveIndex] = useState(0);
  const [drag, setDrag] = useState({ x: 0, y: 0, active: false });
  const [flyCard, setFlyCard] = useState(null); // { id, card, kind, startX, startY, startRot }
  const [loadingMore, setLoadingMore] = useState(false);

  const deckRef = useRef(deck);
  const indexRef = useRef(activeIndex);
  const flyCardRef = useRef(flyCard);
  const dragStartRef = useRef(null);
  const dragDeltaRef = useRef({ x: 0, y: 0 });
  const fetchingRef = useRef(false);
  const brokenKeysRef = useRef(new Set());
  const flySeqRef = useRef(0);
  const flyTimerRef = useRef(0);

  deckRef.current = deck;
  indexRef.current = activeIndex;
  flyCardRef.current = flyCard;

  useEffect(() => {
    return () => {
      if (flyTimerRef.current) window.clearTimeout(flyTimerRef.current);
    };
  }, []);

  const fetchMoreCards = useCallback(async (excludeKeys) => {
    if (fetchingRef.current) return;
    fetchingRef.current = true;
    setLoadingMore(true);
    try {
      const data = await getDiscoverCards({
        mediaType: 'all',
        limit: 24,
        exclude: excludeKeys,
      });
      const incoming = (data.cards || []).filter(
        (c) => c.image && !brokenKeysRef.current.has(c.key)
      );
      if (incoming.length > 0) {
        const checks = await Promise.all(
          incoming.map(async (c) => ({ card: c, ok: await preloadImage(c.image) }))
        );
        const valid = [];
        for (const { card, ok } of checks) {
          if (ok) valid.push(card);
          else brokenKeysRef.current.add(card.key);
        }
        if (valid.length > 0) {
          setDeck((prev) => {
            const existing = new Set(prev.map((c) => c.key));
            const unique = valid.filter((c) => !existing.has(c.key));
            return unique.length > 0 ? [...prev, ...unique] : prev;
          });
        }
      }
    } catch {
      // Keep fallback cards seamlessly
    } finally {
      fetchingRef.current = false;
      setLoadingMore(false);
    }
  }, []);

  useEffect(() => {
    fetchMoreCards(FALLBACK_CARDS.map((c) => c.key));
  }, [fetchMoreCards]);

  useEffect(() => {
    const remaining = deck.length - activeIndex;
    if (remaining < 10 && !fetchingRef.current) {
      fetchMoreCards(deck.map((c) => c.key));
    }
  }, [deck, activeIndex, fetchMoreCards]);

  const swipeNext = useCallback((dir = 1, startX = 0, startY = 0) => {
    const curDeck = deckRef.current;
    const curIdx = indexRef.current;
    if (curDeck.length <= 1 || flyCardRef.current) return;

    const currentCard = curDeck[curIdx % curDeck.length];
    const id = ++flySeqRef.current;

    dragDeltaRef.current = { x: 0, y: 0 };
    setDrag({ x: 0, y: 0, active: false });
    setActiveIndex(curIdx + 1);

    setFlyCard({
      id,
      card: currentCard,
      kind: dir < 0 ? 'exit-left' : 'exit-right',
      startX,
      startY,
      startRot: startX * 0.055,
    });
    if (flyTimerRef.current) window.clearTimeout(flyTimerRef.current);
    flyTimerRef.current = window.setTimeout(() => {
      setFlyCard((cur) => (cur?.id === id ? null : cur));
    }, 330);
  }, []);

  const swipePrev = useCallback(() => {
    const curDeck = deckRef.current;
    const curIdx = indexRef.current;
    if (curIdx <= 0 || flyCardRef.current) return;

    const prevIdx = curIdx - 1;
    const incomingCard = curDeck[prevIdx % curDeck.length];
    const id = ++flySeqRef.current;

    dragDeltaRef.current = { x: 0, y: 0 };
    setDrag({ x: 0, y: 0, active: false });
    setFlyCard({
      id,
      card: incomingCard,
      kind: 'enter-left',
      startX: -340,
      startY: -18,
      startRot: -18,
    });
    if (flyTimerRef.current) window.clearTimeout(flyTimerRef.current);
    flyTimerRef.current = window.setTimeout(() => {
      setActiveIndex(prevIdx);
      setFlyCard((cur) => (cur?.id === id ? null : cur));
    }, 310);
  }, []);

  // Reliable window-level drag listeners so fast flicks & leaving the card never drop!
  useEffect(() => {
    const onMove = (e) => {
      if (!dragStartRef.current) return;
      const dx = e.clientX - dragStartRef.current.x;
      const dy = (e.clientY - dragStartRef.current.y) * 0.22;
      dragDeltaRef.current = { x: dx, y: dy };
      setDrag({ x: dx, y: dy, active: true });
    };

    const onEnd = (e) => {
      if (!dragStartRef.current) return;
      const dx = typeof e.clientX === 'number'
        ? e.clientX - dragStartRef.current.x
        : dragDeltaRef.current.x;
      const dy = dragDeltaRef.current.y;
      dragStartRef.current = null;

      if (dx >= SWIPE_THRESHOLD) {
        swipeNext(1, dx, dy);
      } else if (dx <= -SWIPE_THRESHOLD) {
        swipeNext(-1, dx, dy);
      } else {
        dragDeltaRef.current = { x: 0, y: 0 };
        setDrag({ x: 0, y: 0, active: false });
      }
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onEnd);
    window.addEventListener('pointercancel', onEnd);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onEnd);
      window.removeEventListener('pointercancel', onEnd);
    };
  }, [swipeNext]);

  const onFrontPointerDown = (e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    if (e.target.closest('a') || e.target.closest('button')) return;
    if (flyCardRef.current) return;
    e.preventDefault();
    dragStartRef.current = { x: e.clientX, y: e.clientY };
    dragDeltaRef.current = { x: 0, y: 0 };
    setDrag({ x: 0, y: 0, active: true });
  };

  const shuffleDeck = () => {
    if (flyCardRef.current) return;
    setDeck((prev) => {
      const len = prev.length;
      if (len <= 4) return prev;
      const curIdx = indexRef.current % len;
      const head = prev[curIdx];
      const rest = prev.filter((_, i) => i !== curIdx);
      for (let i = rest.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [rest[i], rest[j]] = [rest[j], rest[i]];
      }
      return [head, ...rest];
    });
    setActiveIndex(0);
    fetchMoreCards(deckRef.current.map((c) => c.key));
  };

  const stackCards = [];
  for (let offset = 0; offset < Math.min(4, deck.length); offset++) {
    stackCards.push(deck[(activeIndex + offset) % deck.length]);
  }

  return (
    <section className="hero" id="hero">
      <div className="hero__bg" aria-hidden="true">
        <div className="hero__bg-gradient" />
      </div>

      <div className="hero__content">
        <div className="hero__text">
          <div className="hero__badge">
            <span>Anime &amp; Manga Discovery</span>
          </div>

          <h1 className="hero__title">
            Find Stories That{' '}
            <span className="gradient-text">Actually Match</span>
            <br />
            Your Taste
          </h1>

          <p className="hero__subtitle">
            Swipe the deck for quick discovery, or search below by mood, genre,
            or a favorite title across 26,000+ anime and manga.
          </p>

          <div className="hero__cta-group">
            <button className="btn-primary" onClick={onExplore} type="button">
              Search Titles
            </button>
            <button className="btn-secondary" onClick={() => swipeNext(1)} type="button">
              Next Random Pick
            </button>
          </div>
        </div>

        {/* Right endless swipeable deck */}
        <div className="hero__deck-col">
          <div className="hero__card-stack">
            {stackCards.map((card, offset) => {
              const isFront = offset === 0;
              const frontStyle = isFront
                ? {
                    transform: `translate3d(${drag.x}px, ${drag.y}px, 0) rotate(${drag.x * 0.055}deg)`,
                    transition: drag.active
                      ? 'none'
                      : 'transform 0.28s cubic-bezier(0.22, 1, 0.36, 1)',
                  }
                : undefined;

              return (
                <div
                  key={card.key}
                  className={`hero__card hero__card--slot-${offset} ${isFront ? 'hero__card--front' : ''} ${isFront && drag.active ? 'is-dragging' : ''}`}
                  style={frontStyle}
                  onPointerDown={isFront ? onFrontPointerDown : undefined}
                >
                  <CardBody card={card} showMal={isFront} />
                </div>
              );
            })}

            {flyCard && (
              <div
                key={`fly-${flyCard.id}`}
                className={`hero__card hero__card--fly hero__card--${flyCard.kind}`}
                style={{
                  '--start-x': `${flyCard.startX}px`,
                  '--start-y': `${flyCard.startY}px`,
                  '--start-rot': `${flyCard.startRot}deg`,
                }}
                aria-hidden="true"
              >
                <CardBody card={flyCard.card} showMal={false} />
              </div>
            )}
          </div>

          <div className="hero__deck-controls">
            <button
              type="button"
              className="hero__deck-btn"
              onClick={swipePrev}
              disabled={activeIndex <= 0 || !!flyCard}
              aria-label="Previous card"
              title="Previous card"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" width="16" height="16">
                <polyline points="15 18 9 12 15 6" />
              </svg>
            </button>

            <button
              type="button"
              className="hero__deck-btn hero__deck-btn--shuffle"
              onClick={shuffleDeck}
              disabled={!!flyCard}
              aria-label="Shuffle deck"
              title="Shuffle new picks"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" width="15" height="15">
                <polyline points="16 3 21 3 21 8" />
                <line x1="4" y1="20" x2="21" y2="3" />
                <polyline points="21 16 21 21 16 21" />
                <line x1="15" y1="15" x2="21" y2="21" />
                <line x1="4" y1="4" x2="9" y2="9" />
              </svg>
              <span>{loadingMore ? 'Loading...' : 'Shuffle'}</span>
            </button>

            <button
              type="button"
              className="hero__deck-btn hero__deck-btn--next"
              onClick={() => swipeNext(1)}
              disabled={!!flyCard}
              aria-label="Next card"
              title="Next card"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" width="16" height="16">
                <polyline points="9 18 15 12 9 6" />
              </svg>
            </button>
          </div>

          <p className="hero__deck-hint">
            Drag card left or right to keep discovering
          </p>
        </div>
      </div>
    </section>
  );
}
