/**
 * airfoil.js — SVG NACA 0012 Airfoil Renderer
 * Draws the airfoil profile and all 43 port markers.
 * Uses the actual NACA 0012 thickness formula for accuracy.
 */

const AIRFOIL = (() => {
  console.log('[AIRFOIL] module loaded');

  // ── NACA 0012 thickness formula ──────────────────────────────
  // y_t = 5t [0.2969√x - 0.1260x - 0.3516x² + 0.2843x³ - 0.1015x⁴]
  // t = 0.12 for NACA 0012
  function naca0012(x) {
    const t = 0.12;
    const yt = 5*t*(0.2969*Math.sqrt(x) - 0.1260*x - 0.3516*x*x + 0.2843*x*x*x - 0.1015*x*x*x*x);
    return { upper: yt, lower: -yt };
  }

  // ── SVG coordinate mapping ───────────────────────────────────
  // x/c range: 0 → 0.75 (our ports go up to 0.75)
  // Map x/c [0, 1] to SVG x [80, 700], midpoint y = 160
  const SVG_X0 = 80, SVG_X1 = 700, SVG_CY = 160, SVG_SCALE_Y = 1200;

  function toSVG(xc, yt) {
    const sx = SVG_X0 + xc * (SVG_X1 - SVG_X0);
    const sy = SVG_CY - yt * SVG_SCALE_Y;
    return { sx, sy };
  }

  // ── Draw airfoil profile ─────────────────────────────────────
  function drawProfile() {
    console.log('[AIRFOIL] drawProfile start');
    const N = 100;
    let upperPts = [], lowerPts = [];
    for (let i = 0; i <= N; i++) {
      const xc = (i / N);
      const { upper, lower } = naca0012(xc);
      upperPts.push(toSVG(xc, upper));
      lowerPts.push(toSVG(xc, lower));
    }
    // Build SVG path
    const up = upperPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.sx.toFixed(1)},${p.sy.toFixed(1)}`).join(' ');
    const lo = lowerPts.slice().reverse().map((p, i) => `${i === 0 ? 'L' : 'L'}${p.sx.toFixed(1)},${p.sy.toFixed(1)}`).join(' ');
    const pathD = `${up} ${lo} Z`;

    const svg = document.getElementById('airfoil-svg');
    if (svg) {
      let defs = svg.querySelector('defs#airfoil-defs');
      if (!defs) {
        defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
        defs.id = 'airfoil-defs';
        defs.innerHTML = `
          <linearGradient id="airfoilGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%"   stop-color="#1e3461"/>
            <stop offset="50%"  stop-color="#1a2d50"/>
            <stop offset="100%" stop-color="#152240"/>
          </linearGradient>
        `;
        svg.insertBefore(defs, svg.firstChild);
      }
    }

    const g = document.getElementById('airfoil-profile-group');
    g.innerHTML = `
      <rect x="0" y="0" width="800" height="320" fill="#10182b" />
      <!-- Airfoil fill -->
      <path d="${pathD}" fill="rgba(108,159,255,0.08)" stroke="#8ab8ff" stroke-width="2"/>
      <!-- Flow streamlines (subtle) -->
      <path d="M10,130 Q40,128 ${SVG_X0},${SVG_CY - naca0012(0).upper * SVG_SCALE_Y}" stroke="#2b3a50" stroke-width="1" fill="none"/>
      <path d="M10,160 Q40,160 ${SVG_X0},${SVG_CY}" stroke="#2b3a50" stroke-width="1" fill="none"/>
      <path d="M10,190 Q40,192 ${SVG_X0},${SVG_CY - naca0012(0).lower * SVG_SCALE_Y}" stroke="#2b3a50" stroke-width="1" fill="none"/>
    `;
  }

  // ── Draw port markers ────────────────────────────────────────
  function drawPorts(ports, selectedId, onHover, onSelect) {
    const g = document.getElementById('port-markers-group');
    g.innerHTML = '';

    ports.forEach(pt => {
      const yt = pt.y_mm / (12.001 * (SVG_SCALE_Y / 12)); // normalise to naca coords
      // Use actual y_mm scaled to the airfoil coordinate system
      // Scale: max y_mm ≈ 12mm → max y_t ≈ 0.06 chord (for NACA 0012 at leading edge)
      // For visualisation, map y_mm [−12, 12] → [+yt, -yt] from chord line
      const yFrac = pt.y_mm / 200; // rough normalisation for display
      const { sx, sy: syCentre } = toSVG(Math.min(pt.x_c, 1.0), 0);
      // Use NACA profile for y position
      const nacaYt = naca0012(Math.min(pt.x_c, 1.0));
      const isUpper = pt.surface_flag === 0; // upper=0 verified
      const profileY = isUpper ? nacaYt.upper : nacaYt.lower;
      const { sy } = toSVG(Math.min(pt.x_c, 1.0), profileY);

      const isMid     = pt.is_interpolated;
      const isSelected= pt.id === selectedId;

      const r    = isSelected ? 6 : isMid ? 3.5 : 4.5;
      const fill = isSelected ? '#fb923c' : isMid ? '#4fffb0' : '#6c9fff';
      const stroke= isSelected ? '#fff' : 'none';

      const el = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      el.classList.add('port-marker');
      if (isSelected) el.classList.add('selected');
      el.setAttribute('data-id', pt.id);

      el.innerHTML = `
        ${isSelected ? `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="10" fill="rgba(251,146,60,0.2)"/>` : ''}
        <circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.5"
          style="filter: drop-shadow(0 0 ${isSelected ? 6 : 3}px ${fill}aa)"/>
      `;
      el.addEventListener('mouseenter', () => onHover(pt));
      el.addEventListener('mouseleave', () => onHover(null));
      el.addEventListener('click', () => onSelect(pt));

      g.appendChild(el);
    });
  }

  return { drawProfile, drawPorts, toSVG, naca0012 };
})();
