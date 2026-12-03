// Reference sign animations: one clip per word as a stick figure (no video, no faces).
// signs/signs.bin is uint16 [401][16][57][2], made by the Kaggle script chinholt-sign-animations-export.
const URL_BIN = 'signs/signs.bin';
const N = 401, T = 16, V = 57, MISSING = 65535, RANGE = 4;
const ASPECT = 4 / 3;        // dataset video width / height, y is stored in units of x
const VIEW = 3.3;            // shoulder widths shown across the canvas
const LOOP = 2.2, HOLD = 0.6;
// pose points: 0 nose, 1-2 eyes, 3-4 ears, 5-6 mouth, 7-8 shoulders, 9-10 elbows, 11-12 wrists, 13-14 hips
const BODY = [[7, 8], [7, 9], [9, 11], [8, 10], [10, 12], [7, 13], [8, 14], [13, 14]];
const HP = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];

let data = null, loading = null, raf = 0, job = 0;

export function loadSigns() {
  if (!loading) {
    loading = fetch(URL_BIN).then((r) => { if (!r.ok) throw new Error(`signs ${r.status}`); return r.arrayBuffer(); })
      .then((b) => { if (b.byteLength !== N * T * V * 4) throw new Error('signs.bin has the wrong size'); data = new Uint16Array(b); });
    loading.catch(() => { loading = null; });
  }
  return loading;
}

export function stopSign() { cancelAnimationFrame(raf); job++; }

// point v of class c at fractional frame f -> [x, y] in shoulder widths, or null when not tracked
function point(c, f, v) {
  const a = Math.floor(f), b = Math.min(T - 1, a + 1), w = f - a;
  const ia = ((c * T + a) * V + v) * 2, ib = ((c * T + b) * V + v) * 2;
  const ma = data[ia] === MISSING, mb = data[ib] === MISSING;
  if (ma && mb) return null;
  const de = (q) => (q / 65534) * 2 * RANGE - RANGE;
  const ax = de(data[ma ? ib : ia]), ay = de(data[(ma ? ib : ia) + 1]);
  const bx = de(data[mb ? ia : ib]), by = de(data[(mb ? ia : ib) + 1]);
  return [ax + (bx - ax) * w, (ay + (by - ay) * w) / ASPECT];
}

export async function playSign(canvas, c, mirror = true) {
  stopSign();
  const mine = job;
  await loadSigns();
  if (mine !== job) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1), size = canvas.clientWidth || 240;
  canvas.width = canvas.height = Math.round(size * dpr);
  const ctx = canvas.getContext('2d'), S = canvas.width, k = S / VIEW;
  const css = getComputedStyle(canvas);
  const colBody = css.getPropertyValue('--muted').trim() || '#888', colHand = css.getPropertyValue('--accent').trim() || '#2dd4bf';
  const colHand2 = css.getPropertyValue('--warn').trim() || '#f59e0b';
  const px = (p) => [S / 2 + (mirror ? -p[0] : p[0]) * k, S * 0.42 + p[1] * k];
  const line = (a, b) => { if (!a || !b) return; const p = px(a), q = px(b); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); };
  const t0 = performance.now();

  const frame = (now) => {
    if (mine !== job) return;
    const u = ((now - t0) / 1000) % (LOOP + HOLD);
    const f = Math.min(1, u / LOOP) * (T - 1);
    const P = Array.from({ length: V }, (_, v) => point(c, f, v));
    ctx.clearRect(0, 0, S, S);
    ctx.lineCap = ctx.lineJoin = 'round';
    // body
    ctx.strokeStyle = colBody; ctx.lineWidth = S * 0.022; ctx.beginPath();
    BODY.forEach(([a, b]) => line(P[a], P[b])); ctx.stroke();
    // head
    if (P[0] && P[3] && P[4]) {
      const n = px(P[0]), r = Math.max(S * 0.05, Math.abs(px(P[3])[0] - px(P[4])[0]) * 0.62);
      ctx.beginPath(); ctx.arc(n[0], n[1] - r * 0.15, r, 0, 2 * Math.PI); ctx.stroke();
    }
    // hands, drawn last so they stay on top
    [[15, colHand2], [36, colHand]].forEach(([o, col]) => {
      if (!P[o]) return;
      ctx.strokeStyle = col; ctx.lineWidth = S * 0.016; ctx.beginPath();
      for (let j = 1; j < 21; j++) line(P[o + HP[j]], P[o + j]);
      [[5, 9], [9, 13], [13, 17]].forEach(([a, b]) => line(P[o + a], P[o + b]));
      ctx.stroke();
    });
    // progress bar
    ctx.fillStyle = colHand; ctx.globalAlpha = 0.6;
    ctx.fillRect(0, S - S * 0.012, S * Math.min(1, u / LOOP), S * 0.012); ctx.globalAlpha = 1;
    raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);
}
