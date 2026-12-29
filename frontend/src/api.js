/**
 * api.js — Thin fetch wrapper for the Zesty backend.
 */

const API_BASE = 'http://localhost:8000';

/**
 * Get recommendations from the AI agent pipeline.
 */
export async function getRecommendations(query, page = 0) {
  const res = await fetch(`${API_BASE}/recommend`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, page }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }

  return res.json();
}

/**
 * Fetch a shuffled batch of popular, high-rated anime & manga cards for the
 * endless Hero discovery deck.
 */
export async function getDiscoverCards({ mediaType = 'all', limit = 20, exclude = [] } = {}) {
  const params = new URLSearchParams({
    media_type: mediaType,
    limit: String(limit),
  });
  if (exclude.length > 0) {
    params.set('exclude', exclude.slice(-150).join(','));
  }
  const res = await fetch(`${API_BASE}/discover?${params.toString()}`);
  if (!res.ok) throw new Error('Failed to load discovery cards');
  return res.json();
}

/**
 * Health check — verify backend is reachable.
 */
export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error('Backend unreachable');
  return res.json();
}
