import { useEffect, useState } from 'react';
import { getDiscoverCards } from '../api';
import zestyLogo from '../assets/zesty-logo.jpg';
import JapaneseBackdrop from './JapaneseBackdrop';
import './LaunchIntroOverlay.css';

const CURATED_POOL = [
  { key: 'a-aot', title: 'Attack on Titan', tag: 'Action', image: 'https://cdn.myanimelist.net/images/anime/10/47347l.jpg' },
  { key: 'a-dn', title: 'Death Note', tag: 'Thriller', image: 'https://cdn.myanimelist.net/images/anime/9/9453l.jpg' },
  { key: 'm-ber', title: 'Berserk', tag: 'Manga', image: 'https://cdn.myanimelist.net/images/manga/1/157897l.jpg' },
  { key: 'a-sg', title: 'Steins;Gate', tag: 'Sci-Fi', image: 'https://cdn.myanimelist.net/images/anime/5/73199l.jpg' },
  { key: 'a-yn', title: 'Your Name', tag: 'Romance', image: 'https://cdn.myanimelist.net/images/anime/5/87048l.jpg' },
  { key: 'a-fmab', title: 'Fullmetal Alchemist: Brotherhood', tag: 'Adventure', image: 'https://cdn.myanimelist.net/images/anime/1208/94745l.jpg' },
  { key: 'a-hxh', title: 'Hunter x Hunter', tag: 'Shounen', image: 'https://cdn.myanimelist.net/images/anime/1337/99013l.jpg' },
  { key: 'a-vs', title: 'Vinland Saga', tag: 'Historical', image: 'https://cdn.myanimelist.net/images/anime/1500/103005l.jpg' },
  { key: 'a-cb', title: 'Cowboy Bebop', tag: 'Classic', image: 'https://cdn.myanimelist.net/images/anime/4/19644l.jpg' },
  { key: 'a-mon', title: 'Monster', tag: 'Mystery', image: 'https://cdn.myanimelist.net/images/anime/10/18793l.jpg' },
  { key: 'a-sa', title: 'Spirited Away', tag: 'Fantasy', image: 'https://cdn.myanimelist.net/images/anime/6/79597l.jpg' },
  { key: 'm-vag', title: 'Vagabond', tag: 'Manga', image: 'https://cdn.myanimelist.net/images/manga/1/259070l.jpg' },
  { key: 'a-cg', title: 'Code Geass', tag: 'Mecha', image: 'https://cdn.myanimelist.net/images/anime/1032/135088l.jpg' },
  { key: 'a-mp', title: 'Mob Psycho 100', tag: 'Supernatural', image: 'https://cdn.myanimelist.net/images/anime/8/80356l.jpg' },
];

const CARD_COUNT = 7;
const NEXT_CACHE_KEY = 'zesty_intro_next_cards_7';
const LAST_KEYS_KEY = 'zesty_intro_last_keys_7';

function pickInitialIntroCards() {
  try {
    const cachedRaw = window.localStorage.getItem(NEXT_CACHE_KEY);
    if (cachedRaw) {
      const cached = JSON.parse(cachedRaw);
      if (Array.isArray(cached) && cached.length === CARD_COUNT && cached.every((c) => c?.image)) {
        window.localStorage.removeItem(NEXT_CACHE_KEY);
        window.localStorage.setItem(LAST_KEYS_KEY, JSON.stringify(cached.map((c) => c.key)));
        return cached;
      }
    }
  } catch {
    // Ignore storage issues
  }

  let lastKeys = [];
  try {
    lastKeys = JSON.parse(window.localStorage.getItem(LAST_KEYS_KEY) || '[]');
  } catch {
    lastKeys = [];
  }

  const eligible = CURATED_POOL.filter((c) => !lastKeys.includes(c.key));
  const pool = eligible.length >= CARD_COUNT ? [...eligible] : [...CURATED_POOL];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  const chosen = pool.slice(0, CARD_COUNT);
  try {
    window.localStorage.setItem(LAST_KEYS_KEY, JSON.stringify(chosen.map((c) => c.key)));
  } catch {
    // Ignore storage issues
  }
  return chosen;
}

/**
 * 7-card fanned launch intro — locked at mount so cards never swap mid-animation,
 * slightly brisker pacing (~4.2s), and pre-caches 7 fresh live cards for the next refresh.
 */
export default function LaunchIntroOverlay({ onComplete, durationMs = 4200 }) {
  const [cards] = useState(pickInitialIntroCards);
  const [exiting, setExiting] = useState(false);

  const prefersReduced =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const effectiveDuration = prefersReduced ? 1500 : durationMs;

  useEffect(() => {
    getDiscoverCards({ mediaType: 'all', limit: 18 })
      .then((data) => {
        const list = (data?.cards || []).filter((c) => c?.image);
        if (list.length < CARD_COUNT) return;
        const verified = [];
        let pending = list.length;
        list.forEach((c) => {
          const img = new Image();
          const finish = (ok) => {
            if (ok && verified.length < CARD_COUNT) {
              verified.push({
                key: c.key,
                title: c.title_english || c.title,
                tag: (c.genres?.[0] || c.format || c.media_type || '').toUpperCase(),
                image: c.image,
              });
            }
            pending -= 1;
            if ((verified.length === CARD_COUNT || pending === 0) && verified.length === CARD_COUNT) {
              try {
                window.localStorage.setItem(NEXT_CACHE_KEY, JSON.stringify(verified));
              } catch {
                // Ignore quota errors
              }
            }
          };
          img.onload = () => finish(img.naturalWidth > 40);
          img.onerror = () => finish(false);
          img.src = c.image;
        });
      })
      .catch(() => {
        // Offline fallback is fine
      });
  }, []);

  // Hide page scrollbar while launch animation is visible
  useEffect(() => {
    const prevBodyOverflow = document.body.style.overflow;
    const prevHtmlOverflow = document.documentElement.style.overflow;
    document.body.style.overflow = 'hidden';
    document.documentElement.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = prevBodyOverflow;
      document.documentElement.style.overflow = prevHtmlOverflow;
    };
  }, []);

  useEffect(() => {
    const exitTimer = window.setTimeout(() => setExiting(true), effectiveDuration - 520);
    const doneTimer = window.setTimeout(onComplete, effectiveDuration);

    return () => {
      window.clearTimeout(exitTimer);
      window.clearTimeout(doneTimer);
    };
  }, [effectiveDuration, onComplete]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Zesty launch animation"
      className={`intro-overlay ${exiting ? 'intro-overlay--exit' : ''}`}
    >
      <div className="intro-overlay__bg" aria-hidden="true">
        <JapaneseBackdrop />
      </div>

      <div className="intro-overlay__stage" aria-hidden="true">
        <div className="intro-overlay__deck">
          {cards.map((card, i) => (
            <div key={card.key} className={`intro-card intro-card--slot-${i}`}>
              <img
                src={card.image}
                alt=""
                className="intro-card__img"
                decoding="sync"
                loading="eager"
              />
              <div className="intro-card__shade">
                <span className="intro-card__tag">{card.tag}</span>
                <span className="intro-card__title">{card.title}</span>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="intro-overlay__brand">
        <img src={zestyLogo} alt="Zesty" className="intro-overlay__logo" />
        <div className="intro-overlay__bar-accent" aria-hidden="true" />
        <p className="intro-overlay__tagline">Anime &amp; Manga Discovery</p>
      </div>
    </div>
  );
}
