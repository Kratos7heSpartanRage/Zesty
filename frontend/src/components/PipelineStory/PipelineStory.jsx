import { useEffect, useRef } from 'react';
import './PipelineStory.css';

const PIPELINE_NODES = [
  {
    step: '01',
    title: 'Process Query',
    node: 'process_node',
    desc: 'Parses natural-language queries to extract genre/mood tags, detect anime or manga type, identify reference titles, detect explicit format asks, and score complexity.',
  },
  {
    step: '02',
    title: 'Reasoning Engine',
    node: 'simple_reasoning_node / deep_reasoning_node',
    desc: 'Routes to fast or deep reasoning based on complexity. Expands tags via PMI co-occurrence, translates hints, and resolves canonical Season 1 reference entries.',
  },
  {
    step: '03',
    title: 'Hybrid Recommend',
    node: 'recommend_node',
    desc: 'Scores 26,000+ entries using Sentence-BERT semantic cosine, IDF-weighted tag overlap, Bayesian quality rating, log-scaled popularity, and format multipliers.',
  },
  {
    step: '04',
    title: 'Evaluate Quality',
    node: 'evaluator_node',
    desc: 'Measures core tag coverage, genre diversity, and average rating. Flags low-coverage or thin result sets for automatic refinement.',
  },
  {
    step: '05',
    title: 'Refine Loop',
    node: 'refine_node',
    desc: 'Applies targeted fallbacks when quality is below threshold: adds uncovered tags, switches strategy, or relaxes strictness (max 2 cycles).',
  },
  {
    step: '06',
    title: 'Normalize & Return',
    node: 'output_node',
    desc: 'Formats the final page of 24 deduplicated entries with English/romaji titles, covers, MyAnimeList links, scores, synopses, and reasoning traces.',
  },
];

export default function PipelineStory() {
  const nodesRef = useRef([]);

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('visible');
          }
        });
      },
      { threshold: 0.25 }
    );

    nodesRef.current.forEach((el) => {
      if (el) observer.observe(el);
    });

    return () => observer.disconnect();
  }, []);

  return (
    <section className="pipeline" id="pipeline">
      <div className="pipeline__header">
        <p className="section-label">Architecture</p>
        <h2 className="section-title">
          A <span className="gradient-text">7-Node Pipeline</span>
          <br />Behind Every Recommendation
        </h2>
        <p className="section-subtitle" style={{ margin: '0 auto' }}>
          Each query passes through parsing, reasoning, hybrid ranking, evaluation,
          and bounded refinement to deliver clean, explainable picks.
        </p>
      </div>

      <div className="pipeline__timeline">
        <div className="pipeline__line" />
        {PIPELINE_NODES.map((node, i) => (
          <div
            key={node.step}
            className="pipeline__node"
            ref={(el) => (nodesRef.current[i] = el)}
          >
            <div className="pipeline__dot" />
            <div className="pipeline__card">
              <span className="pipeline__icon" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', fontWeight: 700, color: 'var(--accent-orange-light)' }}>
                STEP {node.step}
              </span>
              <h3 className="pipeline__card-title">{node.title}</h3>
              <p className="pipeline__card-node">{node.node}</p>
              <p className="pipeline__card-desc">{node.desc}</p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
