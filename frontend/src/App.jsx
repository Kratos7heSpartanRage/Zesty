import { useState, useCallback } from 'react';
import JapaneseBackdrop from './components/JapaneseBackdrop';
import LaunchIntroOverlay from './components/LaunchIntroOverlay';
import Hero from './components/Hero/Hero';
import RecommendationEngine from './components/RecommendationEngine/RecommendationEngine';
import WhyThisResult from './components/WhyThisResult/WhyThisResult';
import './App.css';

const TEAM = [
  {
    name: 'Mayank',
    role: 'Co-Creator',
    bio: 'Focused on bringing smart discovery, clean product polish, and a great browsing experience to anime and manga fans.',
  },
  {
    name: 'Shrinivas',
    role: 'Co-Creator',
    bio: 'Helped shape Zesty from concept to working product, focusing on recommendation quality and user experience.',
  },
  {
    name: 'Satyam',
    role: 'Co-Creator',
    bio: 'Worked on building and refining the core features that make discovering new stories effortless.',
  },
];

const HOW_IT_WORKS_STEPS = [
  {
    num: '01',
    title: 'Tell us your vibe',
    desc: 'Type a mood, a genre, or a show or manga you already enjoyed — no special keywords needed.',
  },
  {
    num: '02',
    title: 'We match stories, not just tags',
    desc: 'Zesty compares plot themes, genres, and community ratings together so recommendations feel genuinely similar.',
  },
  {
    num: '03',
    title: 'No sequel clutter',
    desc: 'We surface where a story actually starts instead of filling your screen with later seasons, specials, or fillers.',
  },
  {
    num: '04',
    title: 'Tailored over time',
    desc: 'Every time you return, your landing picks reflect your recent searches so you always have fresh titles waiting.',
  },
];

const FAQ_ITEMS = [
  {
    q: 'How do I get the best recommendations?',
    a: 'Include a mood or genre (like "cozy slice of life comedy") or name a title you love (like "dark psychological anime like Death Note").',
  },
  {
    q: 'Why do newer titles sometimes show a notice?',
    a: 'Our current catalog covers releases up to August 2023. If a newer title is not listed yet, we let you know and still suggest relevant matches.',
  },
  {
    q: 'Can I browse without searching?',
    a: 'Yes. Swipe the deck at the top or scroll straight down to browse picks tailored from your recent searches and popular favorites.',
  },
];

export default function App() {
  const [showIntro, setShowIntro] = useState(true);
  const [activeFooterSection, setActiveFooterSection] = useState(null); // null | 'about' | 'how' | 'faq'

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTrace, setDrawerTrace] = useState([]);
  const [drawerRefinements, setDrawerRefinements] = useState(0);

  const handleIntroComplete = useCallback(() => {
    setShowIntro(false);
  }, []);

  const handleOpenTrace = (trace, refinementCount) => {
    setDrawerTrace(trace);
    setDrawerRefinements(refinementCount);
    setDrawerOpen(true);
  };

  const scrollTo = (id) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  };

  const openFooterSection = (section) => {
    setActiveFooterSection(section);
    window.setTimeout(() => scrollTo('info-section'), 60);
  };

  return (
    <>
      {showIntro && <LaunchIntroOverlay onComplete={handleIntroComplete} />}

      {/* ── Global moving Japanese backdrop ──────────────────────────────── */}
      <div className="app-bg" aria-hidden="true">
        <JapaneseBackdrop />
      </div>

      {/* ── Clean Minimal Top Bar ────────────────────────────────────────── */}
      <nav className="nav">
        <button className="nav__brand" onClick={() => scrollTo('hero')} type="button" aria-label="Zesty">
          <span className="nav__brand-text" aria-hidden="true">
            <span className="brand-ch brand-ch--z">Z</span>
            <span className="brand-ch brand-ch--e">E</span>
            <span className="brand-ch brand-ch--s">S</span>
            <span className="brand-ch brand-ch--t">T</span>
            <span className="brand-ch brand-ch--y">Y</span>
          </span>
        </button>
      </nav>

      {/* ── Main Landing Page ────────────────────────────────────────────── */}
      <main className="app-main">
        <Hero onExplore={() => scrollTo('recommend')} />

        <div className="app-divider" />
        <RecommendationEngine onOpenTrace={handleOpenTrace} />

        {/* Distinct footer-triggered sections: About Us / How It Works / FAQ */}
        {activeFooterSection && (
          <section className="info-section" id="info-section">
            <div className="info-section__header">
              <div>
                <p className="section-label">
                  {activeFooterSection === 'about'
                    ? 'About Us'
                    : activeFooterSection === 'how'
                    ? 'How It Works'
                    : 'Help & FAQ'}
                </p>
                <h2 className="section-title">
                  {activeFooterSection === 'about' && (
                    <>Built by <span className="gradient-text">Mayank, Shrinivas &amp; Satyam</span></>
                  )}
                  {activeFooterSection === 'how' && (
                    <>How Zesty <span className="gradient-text">Picks Your Next Title</span></>
                  )}
                  {activeFooterSection === 'faq' && (
                    <>Common <span className="gradient-text">Questions</span></>
                  )}
                </h2>
              </div>
              <button
                type="button"
                className="info-section__close"
                onClick={() => setActiveFooterSection(null)}
              >
                Close
              </button>
            </div>

            {activeFooterSection === 'about' && (
              <>
                <p className="info-section__lead">
                  Zesty started as a shared passion project by three friends who were tired of
                  scrolling through the same recommendations and getting spoiled by random sequels.
                  Our goal is simple: help anyone discover great anime and manga fast.
                </p>
                <div className="info-section__grid">
                  {TEAM.map((member) => (
                    <div key={member.name} className="info-card">
                      <span className="info-card__badge">{member.role}</span>
                      <h3>{member.name}</h3>
                      <p>{member.bio}</p>
                    </div>
                  ))}
                </div>
              </>
            )}

            {activeFooterSection === 'how' && (
              <div className="info-section__grid info-section__grid--4">
                {HOW_IT_WORKS_STEPS.map((step) => (
                  <div key={step.num} className="info-card">
                    <span className="info-card__badge">{step.num}</span>
                    <h3>{step.title}</h3>
                    <p>{step.desc}</p>
                  </div>
                ))}
              </div>
            )}

            {activeFooterSection === 'faq' && (
              <div className="info-section__grid">
                {FAQ_ITEMS.map((item) => (
                  <div key={item.q} className="info-card">
                    <h3>{item.q}</h3>
                    <p>{item.a}</p>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {/* ── Clean Human-Friendly Site Footer ───────────────────────────── */}
        <footer className="site-footer" id="footer">
          <div className="site-footer__inner">
            <div className="site-footer__brand-col">
              <div className="site-footer__brand" aria-label="Zesty">
                <span className="nav__brand-text" aria-hidden="true">
                  <span className="brand-ch brand-ch--z">Z</span>
                  <span className="brand-ch brand-ch--e">E</span>
                  <span className="brand-ch brand-ch--s">S</span>
                  <span className="brand-ch brand-ch--t">T</span>
                  <span className="brand-ch brand-ch--y">Y</span>
                </span>
              </div>
              <p className="site-footer__desc">
                Discover your next favorite anime or manga — tailored to your mood,
                taste, and the stories you already love.
              </p>
            </div>

            <div className="site-footer__col">
              <h4>About</h4>
              <button type="button" onClick={() => openFooterSection('about')}>About Us</button>
              <button type="button" onClick={() => openFooterSection('how')}>How It Works</button>
            </div>

            <div className="site-footer__col">
              <h4>Help</h4>
              <button type="button" onClick={() => openFooterSection('faq')}>FAQ</button>
              <a href="https://myanimelist.net" target="_blank" rel="noopener noreferrer">
                MyAnimeList
              </a>
              <span className="site-footer__note">Titles covered up to Aug 2023</span>
            </div>
          </div>

          <div className="site-footer__bottom">
            <span>Zesty · Made by Mayank, Shrinivas &amp; Satyam</span>
            <span>Links open MyAnimeList in a new tab</span>
          </div>
        </footer>
      </main>

      {/* ── Reasoning Trace Drawer ────────────────────────────────────────── */}
      <WhyThisResult
        isOpen={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        trace={drawerTrace}
        refinementCount={drawerRefinements}
      />
    </>
  );
}
