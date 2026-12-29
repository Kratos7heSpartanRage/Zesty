import { useEffect, useRef } from 'react';

const CHARS =
  'アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン' +
  'あいうえおかきくけこさしすせそたちつてとなにぬねの' +
  '夢星風炎力魂剣闇光月花雪海空心道影龍真桜愛命物語鬼刃神';

/**
 * Full-viewport animated Japanese character backdrop tuned for strong legibility
 * over rich dark-with-color gradients without distracting from foreground cards.
 */
export default function JapaneseBackdrop() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let animId = 0;
    let width = 0;
    let height = 0;
    let particles = [];

    const createParticles = () => {
      const area = width * height;
      const count = Math.min(Math.max(Math.floor(area / 10000), 80), 200);
      particles = Array.from({ length: count }, () => {
        const x = Math.random() * width;
        const p_side = width > 0 ? x / width : 0.5;
        let color;
        if (p_side < 0.45) {
          // Left side leans darker purple/violet energy
          color = Math.random() < 0.78 ? [136, 98, 224] : [232, 228, 244];
        } else if (p_side > 0.55) {
          // Right side leans strongly sunset orange/amber energy
          color = Math.random() < 0.78 ? [255, 146, 68] : [255, 224, 186];
        } else {
          // Center seam sparks soft magenta/white where the two powers collide
          color = Math.random() < 0.5 ? [232, 112, 182] : [248, 244, 255];
        }
        return {
          x,
          y: Math.random() * height,
          char: CHARS[Math.floor(Math.random() * CHARS.length)],
          size: 12 + Math.random() * 15,
          speedY: 0.14 + Math.random() * 0.3,
          speedX: (Math.random() - 0.5) * 0.12,
          opacity: 0.08 + Math.random() * 0.11,
          phase: Math.random() * Math.PI * 2,
          color,
        };
      });
    };

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      createParticles();
    };

    const drawFrame = (t) => {
      ctx.clearRect(0, 0, width, height);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (const p of particles) {
        if (!prefersReduced) {
          p.y += p.speedY;
          p.x += p.speedX + Math.sin(t * 0.00045 + p.phase) * 0.08;
          if (p.y > height + 30) {
            p.y = -24;
            p.x = Math.random() * width;
            p.char = CHARS[Math.floor(Math.random() * CHARS.length)];
          }
          if (p.x < -30) p.x = width + 24;
          if (p.x > width + 30) p.x = -24;
        }

        const [r, g, b] = p.color;
        ctx.font = `500 ${p.size}px "Noto Sans JP", "Inter", sans-serif`;
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${p.opacity})`;
        ctx.fillText(p.char, p.x, p.y);
      }

      if (!prefersReduced) {
        animId = window.requestAnimationFrame(drawFrame);
      }
    };

    resize();
    drawFrame(0);
    window.addEventListener('resize', resize);

    return () => {
      window.removeEventListener('resize', resize);
      if (animId) window.cancelAnimationFrame(animId);
    };
  }, []);

  return <canvas ref={canvasRef} className="app-bg__jp-canvas" aria-hidden="true" />;
}
