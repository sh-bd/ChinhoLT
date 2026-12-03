console.log("%cChinhoLT%c  Bangla Sign Language recognition\nModel and website built from scratch by Md. Shamimul Haque", "font:700 20px sans-serif;color:#2dd4bf", "font:14px sans-serif");
// ChinhoLT web demo: MediaPipe HolisticLandmarker (tasks-vision; same holistic graph as the Python extraction)
// -> raw 75x4 landmarks per frame -> 16-frame clip -> ChinhoLT (ONNX) in a Web Worker.
import { FilesetResolver, HolisticLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs';
import { playSign, stopSign } from './signs.js';
//
// Input format reproduced from training (verified against the checkpoints' BatchNorm statistics):
//   landmarks 0-32  : all 33 MediaPipe pose points, channels x, y, z, visibility
//   landmarks 33-53 : LEFT hand (signer's left), 21 points, x, y, z, 1   | all zeros if not detected
//   landmarks 54-74 : RIGHT hand (signer's right)                         | all zeros if not detected
//   un-mirrored image coordinates (the camera preview is mirrored for display only)
//   16 frames sampled uniformly over the whole sign

const MP_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const MP_MODEL = 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task';
const T = 16, NL = 75, FR = NL * 4, NCLS = 401;
const qs = new URLSearchParams(location.search);
const MODEL_URL = `model/chinholt_${qs.get('model') === 'fp32' ? 'fp32' : 'int8'}.onnx`;

// Training mean: nose sits 0.864 shoulder-widths above the shoulder centre (checkpoint bn_f running mean).
// Used to undo camera aspect-ratio / framing differences ("auto" calibration).
const NOSE_RATIO_TRAIN = 0.864;
// The 3 deterministic temporal views of predict(tta=True) in the notebook.
const lin = (a, b) => Array.from({ length: T }, (_, j) => Math.round(a + (b - a) * j / (T - 1)));
const TTA_VIEWS = [lin(0, 15), lin(1, 15), lin(0, 14)];
// Left/right mirror permutation, identical to FLIP_IDX in the notebook.
const FLIP = Array.from({ length: NL }, (_, i) => i);
for (const [a, b] of [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10], ...Array.from({ length: 11 }, (_, k) => [11 + 2 * k, 12 + 2 * k])]) { FLIP[a] = b; FLIP[b] = a; }
for (let i = 0; i < 21; i++) { FLIP[33 + i] = 54 + i; FLIP[54 + i] = 33 + i; }

// Segmentation (auto mode): a sign = hands appear ... hands gone for END_GAP seconds.
const SEG = { START_FRAMES: 3, PRE_ROLL: 0.3, END_GAP: 0.45, POST_ROLL: 0.25, MIN_DUR: 0.6, MAX_DUR: 4.0 };

const $ = (id) => document.getElementById(id);
const ui = {
  canvas: $('stage'), video: $('video'), file: $('file'), status: $('status'), rec: $('rec'),
  handL: $('hand-l'), handR: $('hand-r'), word: $('word'), conf: $('conf'), top5: $('top5'), history: $('history'),
  start: $('btn-start'), stop: $('btn-stop'), upload: $('btn-upload'), loadbar: $('loadbar'),
  stats: $('stats'), hint: $('hint'), placeholder: $('placeholder'),
  wordSub: $('word-sub'), wordId: $('word-id'), pstate: $('pstate'), tSign: $('t-sign'), tSignView: $('t-sign-view'), tSignFlip: $('t-sign-flip'), tSignWrap: $('t-sign-wrap'), stageWrap: $('stage-wrap'),
  practice: $('practice'), tBn: $('t-bn'), tSub: $('t-sub'), tMsg: $('t-msg'), tScore: $('t-score'),
  vtopics: $('vtopics'), vgrid: $('vgrid'), vsearch: $('vsearch'), vcount: $('vcount'),
};
const ctx = ui.canvas.getContext('2d');
const settings = { mode: 'auto', tta: false, leftHanded: false, calib: 'auto', window: 2.0, minConf: 0.2 };

let labels = Array.from({ length: NCLS }, (_, i) => { const id = `W${String(i + 1).padStart(3, '0')}`; return { id, bn: id, roman: '', en: '', topic: '' }; });
// Topic groups follow the order of the BdSLW401 word list.
const TOPICS = {
  family: ['Family & relations', 'পরিবার'], food: ['Food', 'খাবার'], people: ['Clothing, care & people', 'পোশাক ও মানুষ'],
  items: ['Everyday items', 'নিত্যব্যবহার্য'], home: ['Home', 'ঘরবাড়ি'], tools: ['Tools & objects', 'সরঞ্জাম'], health: ['Health', 'স্বাস্থ্য'],
};
let signMirror = localStorage.getItem('signMirror') !== '0';   // mirror view unless switched off
let target = null, score = { hit: 0, top5: 0, tries: 0 }, vocabTopic = 'all';
let tracker = null, trackerDelegate = '', mpFiles = null, lastTs = 0, worker = null, modelReady = false, trackerReady = false;
let running = false, stream = null;
let buffer = [];                    // {t, f: Float32Array(300), hands: 0..2}
let kSamples = [];                  // auto-calibration samples
let seg = { state: 'idle', handRun: 0, start: 0, lastHand: 0 };
let fps = 0, lastFrameT = 0, modelMs = 0, inflight = false, nextId = 1, pending = new Map();
let smooth = null, lastContinuous = 0;

// ---------------------------------------------------------------- boot
init().catch((e) => setStatus(`Startup failed: ${e.message}`, 'error'));

async function init() {
  bindUI();
  fetch('labels.json').then((r) => r.ok ? r.json() : null).then((l) => { if (Array.isArray(l) && l.length === NCLS) labels = l; }).catch(() => {}).finally(buildVocab);
  setStatus('Loading model…', 'loading');
  worker = new Worker('infer-worker.js', { type: 'module' });
  worker.onmessage = onWorker;
  worker.onerror = (e) => setStatus(`Model worker failed: ${e.message || 'see console'}`, 'error');
  worker.postMessage({ type: 'init', url: MODEL_URL });

  mpFiles = await FilesetResolver.forVisionTasks(MP_WASM);
  await createTracker(qs.get('delegate') === 'cpu' ? 'CPU' : 'GPU');
  trackerReady = true;
  readyCheck();
}

// ---------------------------------------------------------------- MediaPipe tracker (GPU, falls back to CPU)
async function createTracker(delegate) {
  if (tracker) { try { tracker.close(); } catch {} tracker = null; }
  try {
    tracker = await HolisticLandmarker.createFromOptions(mpFiles, {
      baseOptions: { modelAssetPath: MP_MODEL, delegate }, runningMode: 'VIDEO',
      minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minHandLandmarksConfidence: 0.5,
    });
    trackerDelegate = delegate;
  } catch (e) {
    if (delegate === 'GPU') { console.warn('GPU tracker failed, using CPU:', e); return createTracker('CPU'); }
    throw e;
  }
}

// One frame -> {poseLandmarks, leftHandLandmarks, rightHandLandmarks} (first person only).
const EMPTY = { poseLandmarks: undefined, leftHandLandmarks: undefined, rightHandLandmarks: undefined };
const snap = document.createElement('canvas'), snapCtx = snap.getContext('2d', { willReadFrequently: false });
async function track(source) {
  // copy to a canvas: a video that hasn't decoded a frame yet reports 0x0 and crashes the graph
  const w = source.videoWidth || source.width || 0, h = source.videoHeight || source.height || 0;
  if (!w || !h || (source.readyState !== undefined && source.readyState < 2)) return EMPTY;
  if (snap.width !== w || snap.height !== h) { snap.width = w; snap.height = h; }
  snapCtx.drawImage(source, 0, 0, w, h);
  lastTs = Math.max(lastTs + 1, Math.round(performance.now()));   // VIDEO mode needs increasing timestamps
  try {
    const r = tracker.detectForVideo(snap, lastTs);
    return { poseLandmarks: r.poseLandmarks[0], leftHandLandmarks: r.leftHandLandmarks[0], rightHandLandmarks: r.rightHandLandmarks[0] };
  } catch (e) {
    // a failed graph stays broken, so rebuild it and skip this frame
    console.warn('tracker error, rebuilding:', e);
    if (trackerDelegate === 'GPU') setStatus('Graphics tracker failed — switching to CPU…', 'loading');
    await createTracker(trackerDelegate === 'GPU' ? 'CPU' : trackerDelegate);
    return EMPTY;
  }
}

function readyCheck() {
  if (modelReady && trackerReady) {
    setStatus('Ready', 'ready');
    ui.start.disabled = false; ui.upload.disabled = false;
    ui.loadbar.parentElement.hidden = true;
  } else if (modelReady) setStatus('Loading hand & pose tracker…', 'loading');
}

function onWorker(e) {
  const m = e.data;
  if (m.type === 'progress') ui.loadbar.style.width = `${(m.loaded / m.total) * 100}%`;
  else if (m.type === 'ready') { modelReady = true; console.log(`model ready in ${m.ms.toFixed(0)} ms (${m.threads} thread)`); readyCheck(); }
  else if (m.type === 'result' || m.type === 'error') {
    inflight = false;
    const cb = pending.get(m.id); pending.delete(m.id);
    if (m.type === 'error') { console.error(m.message); setStatus(`Inference error: ${m.message}`, 'error'); return; }
    modelMs = m.ms;
    cb && cb(averageBatch(m.probs, m.batch));
  }
}

// ---------------------------------------------------------------- landmarks -> frames
function assignHands(pose, L, R) {
  // Holistic crops each hand from the pose wrist, so labels are normally right; this guards against swaps.
  const d = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
  const lw = pose[15], rw = pose[16];
  if (L && R) return d(L[0], rw) + d(R[0], lw) < d(L[0], lw) + d(R[0], rw) ? [R, L] : [L, R];
  const h = L || R;
  if (!h) return [null, null];
  const dl = d(h[0], lw), dr = d(h[0], rw);
  if (L && dr < 0.4 * dl) return [null, L];
  if (R && dl < 0.4 * dr) return [R, null];
  return [L, R];
}

function toFrame(res, t) {
  const pose = res.poseLandmarks;
  if (!pose) return null;
  const f = new Float32Array(FR);
  for (let i = 0; i < 33; i++) { const p = pose[i]; f[i * 4] = p.x; f[i * 4 + 1] = p.y; f[i * 4 + 2] = p.z; f[i * 4 + 3] = p.visibility ?? 1; }
  const [L, R] = assignHands(pose, res.leftHandLandmarks, res.rightHandLandmarks);
  for (const [h, off] of [[L, 33], [R, 54]]) {
    if (!h) continue;
    for (let i = 0; i < 21; i++) { const p = h[i], o = (off + i) * 4; f[o] = p.x; f[o + 1] = p.y; f[o + 2] = p.z; f[o + 3] = 1; }
  }
  return { t, f, hasL: !!L, hasR: !!R, hands: (L ? 1 : 0) + (R ? 1 : 0) };
}

function sampleCalibration(pose) {
  const n = pose[0], a = pose[11], b = pose[12];
  if (Math.min(n.visibility ?? 1, a.visibility ?? 1, b.visibility ?? 1) < 0.8) return;
  const dy = (a.y + b.y) / 2 - n.y, dx = Math.abs(a.x - b.x), sy = a.y - b.y;
  const need = (dy / NOSE_RATIO_TRAIN) ** 2 - sy * sy;
  if (dx < 1e-3 || need <= 0) return;
  kSamples.push(Math.sqrt(need) / dx);
  if (kSamples.length > 90) kSamples.shift();
}

function xScale(aspect) {
  if (settings.calib === 'off') return 1;
  if (settings.calib === '4:3') return aspect / (4 / 3);
  if (settings.calib === '16:9') return aspect / (16 / 9);
  if (kSamples.length < 10) return aspect / (4 / 3);
  const s = [...kSamples].sort((a, b) => a - b);
  return Math.min(2.5, Math.max(0.6, s[s.length >> 1]));
}

// ---------------------------------------------------------------- clip + inference
function buildBatch(frames, aspect, useTTA) {
  const n = frames.length, k = xScale(aspect), clip = new Float32Array(T * FR);
  for (let j = 0; j < T; j++) {
    const src = frames[Math.round(j * (n - 1) / (T - 1))].f;
    for (let i = 0; i < NL; i++) {
      const o = (j * NL + (settings.leftHanded ? FLIP[i] : i)) * 4, s = i * 4;
      const x = src[s] * k;
      clip[o] = settings.leftHanded ? -x : x; clip[o + 1] = src[s + 1]; clip[o + 2] = src[s + 2] * k; clip[o + 3] = src[s + 3];
    }
  }
  if (!useTTA) return { data: clip, batch: 1 };
  const out = new Float32Array(TTA_VIEWS.length * T * FR);
  TTA_VIEWS.forEach((view, v) => view.forEach((src, j) => out.set(clip.subarray(src * FR, (src + 1) * FR), (v * T + j) * FR)));
  return { data: out, batch: TTA_VIEWS.length };
}

function averageBatch(p, b) {
  const out = new Float32Array(NCLS);
  for (let i = 0; i < b; i++) for (let c = 0; c < NCLS; c++) out[c] += p[i * NCLS + c] / b;
  return out;
}

function classify(frames, aspect, useTTA, cb) {
  if (!modelReady || frames.length < 4) return false;
  const { data, batch } = buildBatch(frames, aspect, useTTA);
  const id = nextId++;
  pending.set(id, cb); inflight = true;
  worker.postMessage({ type: 'run', id, data, batch }, [data.buffer]);
  return true;
}

// ---------------------------------------------------------------- live camera
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) {
    setStatus(location.protocol === 'https:' || location.hostname === 'localhost' ? 'Camera permission denied' : 'Camera needs https:// or localhost', 'error');
    return;
  }
  ui.video.srcObject = stream; await ui.video.play();
  resetState();
  ui.canvas.classList.add('mirror'); ui.placeholder.hidden = true;
  running = true;
  ui.start.disabled = true; ui.stop.disabled = false; ui.stop.textContent = 'Stop'; ui.upload.disabled = true;
  setStatus(settings.mode === 'auto' ? 'Raise your hands to sign' : 'Continuous recognition', 'ready');
  pump();
}

async function pump() {
  let lastVideoTime = -1;
  while (running) {
    const v = ui.video;
    if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
      lastVideoTime = v.currentTime;
      try { onLiveResults(await track(v)); }
      catch (e) { console.error(e); setStatus(`Tracker error: ${e.message || e}`, 'error'); stopCamera(); return; }
    }
    await new Promise(requestAnimationFrame);
  }
}

function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null; ui.video.srcObject = null;
  ui.start.disabled = false; ui.upload.disabled = false; showClear();
  ui.rec.hidden = true; setHands(false, false);
  setStatus('Stopped', '');
}

function onLiveResults(res) {
  const now = performance.now() / 1000;
  fps = lastFrameT ? 0.9 * fps + 0.1 / Math.max(1e-3, now - lastFrameT) : 0; lastFrameT = now;
  draw(res, ui.video);
  const fr = toFrame(res, now);
  const aspect = ui.video.videoWidth / ui.video.videoHeight;
  if (fr) {
    sampleCalibration(res.poseLandmarks);
    buffer.push(fr);
    while (buffer.length && now - buffer[0].t > 6) buffer.shift();
    setHands(fr.hasL, fr.hasR);
  } else setHands(false, false);
  if (settings.mode === 'auto') autoSegment(fr, now, aspect); else continuous(now, aspect);
  renderStats(aspect);
}

function autoSegment(fr, now, aspect) {
  const hands = fr ? fr.hands > 0 : false;
  if (seg.state === 'idle') {
    seg.handRun = hands ? seg.handRun + 1 : 0;
    if (seg.handRun >= SEG.START_FRAMES) {
      const firstHand = buffer[Math.max(0, buffer.length - SEG.START_FRAMES)].t;
      seg = { state: 'rec', handRun: 0, start: firstHand - SEG.PRE_ROLL, lastHand: now };
      ui.rec.hidden = false;
      clearPrediction('Watching your sign…');
    }
    return;
  }
  if (seg.state === 'rec') {
    if (hands) seg.lastHand = now;
    const dur = now - seg.start;
    ui.rec.querySelector('span').textContent = `Recording sign… ${dur.toFixed(1)} s`;
    liveGuess(now, aspect);
    const ended = now - seg.lastHand > SEG.END_GAP, tooLong = dur > SEG.MAX_DUR;
    if (!ended && !tooLong) return;
    const end = ended ? seg.lastHand + SEG.POST_ROLL : now;
    const frames = buffer.filter((b) => b.t >= seg.start && b.t <= end);
    ui.rec.hidden = true;
    seg = { state: tooLong && !ended ? 'wait' : 'idle', handRun: 0, start: 0, lastHand: 0 };
    if (end - (frames[0]?.t ?? end) < SEG.MIN_DUR || frames.length < 6) { clearPrediction('Too short — sign again'); return; }
    setStatus('Recognising…', 'loading'); ui.conf.textContent = 'Recognising…';
    finalGuess(frames, aspect);
    return;
  }
  if (seg.state === 'wait') {         // hands stayed up past MAX_DUR: wait until they are lowered
    if (!hands) seg.state = 'idle';
  }
}

// quick guess on the sign so far while it is still being recorded
function liveGuess(now, aspect) {
  if (inflight || now - lastContinuous < 0.25) return;
  const frames = buffer.filter((b) => b.t >= seg.start);
  if (frames.length < 8) return;
  lastContinuous = now;
  const start = seg.start;
  classify(frames, aspect, false, (p) => {
    if (seg.state !== 'rec' || seg.start !== start) return;   // sign already ended, final result wins
    showPrediction(p, false);
    markLive('Still guessing — keep signing, then lower your hands for the final answer');
  });
}

async function finalGuess(frames, aspect) {
  while (inflight) await new Promise(requestAnimationFrame);    // let the last live guess finish
  classify(frames, aspect, settings.tta, (p) => {
    showPrediction(p, true);
    markFinal();
    if (running) setStatus('Raise your hands to sign', 'ready');
  });
}

function continuous(now, aspect) {
  if (inflight || now - lastContinuous < 0.25) return;
  const frames = buffer.filter((b) => now - b.t <= settings.window);
  const handFrac = frames.filter((b) => b.hands > 0).length / Math.max(1, frames.length);
  if (frames.length < 8 || handFrac < 0.3) { if (smooth) clearPrediction('Waiting for a sign'); smooth = null; return; }
  lastContinuous = now;
  classify(frames, aspect, false, (p) => {
    smooth = smooth ? smooth.map((v, i) => 0.5 * v + 0.5 * p[i]) : p;
    showPrediction(smooth, false);
  });
}

// ---------------------------------------------------------------- uploaded video (closest to the training setup)
async function runUpload(file) {
  if (running) stopCamera();
  const v = ui.video;
  v.srcObject = null; v.src = URL.createObjectURL(file); v.muted = true;
  await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error('cannot decode this video')); });
  ui.canvas.classList.remove('mirror'); ui.placeholder.hidden = true;
  ui.start.disabled = true; ui.upload.disabled = true; ui.stop.disabled = true;
  resetState('Analysing video…');
  await createTracker(trackerDelegate);          // fresh tracking state for a new clip
  const frames = [], steps = Math.max(16, Math.min(120, Math.round(v.duration * 25)));
  const aspect = v.videoWidth / v.videoHeight;
  for (let i = 0; i < steps; i++) {
    await new Promise((ok) => { v.onseeked = ok; v.currentTime = (i + 0.5) * v.duration / steps; });
    const pct = Math.round(((i + 1) / steps) * 100);
    setStatus(`Tracking video… ${pct} %`, 'loading');
    const res = await track(v);
    draw(res, v);
    const fr = toFrame(res, 0);
    if (fr) { sampleCalibration(res.poseLandmarks); frames.push(fr); setHands(fr.hasL, fr.hasR); }
    // live guess on what has been tracked so far, no TTA so it stays quick
    if (frames.length >= 8 && !inflight) {
      classify(frames.slice(), aspect, false, (p) => {
        showPrediction(p, false);
        markLive(`Still guessing — ${pct} % of the video seen, wait for the final answer`);
      });
    }
  }
  ui.start.disabled = false; ui.upload.disabled = false; showClear();
  if (frames.length < 6) { setStatus('No person found in this video', 'error'); clearPrediction('No person found'); return; }
  setStatus('Recognising…', 'loading');
  while (inflight) await new Promise(requestAnimationFrame);    // let the last live guess finish
  classify(frames, aspect, true, (p) => {
    showPrediction(p, true);
    markFinal();
    setStatus(`Video: ${frames.length} frames tracked`, 'ready');
  });
}

// ---------------------------------------------------------------- UI
function showPrediction(p, commit) {
  const top = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 5);
  const c = p[top[0]], sure = c >= settings.minConf, w = labels[top[0]];
  ui.word.textContent = w.bn;
  ui.wordSub.textContent = gloss(w);
  ui.wordId.textContent = w.id; ui.wordId.hidden = false;
  ui.word.classList.toggle('unsure', !sure);
  ui.conf.textContent = sure ? `${(c * 100).toFixed(1)} % confident` : `Not sure (${(c * 100).toFixed(1)} %) — try again`;
  ui.top5.innerHTML = '';
  for (const i of top) {
    const li = document.createElement('li');
    li.innerHTML = `<span class="lbl"><b></b><small></small></span><span class="bar"><i style="width:${(p[i] * 100).toFixed(1)}%"></i></span><span class="pct">${(p[i] * 100).toFixed(1)}</span>`;
    li.querySelector('b').textContent = labels[i].bn;
    li.querySelector('small').textContent = labels[i].en;
    li.classList.toggle('is-target', i === target);
    ui.top5.appendChild(li);
  }
  if (!commit) return;
  if (sure) {
    const chip = document.createElement('button');
    chip.textContent = w.bn; chip.title = `${w.en} · ${(c * 100).toFixed(1)} %`;
    chip.onclick = () => setTarget(top[0]);
    ui.history.prepend(chip);
    while (ui.history.children.length > 12) ui.history.lastChild.remove();
    flashCard(top[0]);
  }
  if (target !== null) judge(top);
}

// ---------------------------------------------------------------- practice + vocabulary
const same = (w) => w.roman.toLowerCase().replace(/[^a-z]/g, '') === w.en.toLowerCase().replace(/[^a-z]/g, '');
const gloss = (w) => (!w.roman ? '' : same(w) ? w.en : `${w.roman} · ${w.en}`);
function setTarget(i) {
  target = i;
  const w = labels[i];
  ui.tBn.textContent = w.bn; ui.tSub.textContent = `${gloss(w)} · ${w.id}`;
  ui.practice.classList.add('active'); ui.tMsg.textContent = 'Sign it now — lower your hands when done.'; ui.tMsg.className = '';
  document.querySelectorAll('.wcard.is-target').forEach((e) => e.classList.remove('is-target'));
  ui.vgrid.children[i]?.classList.add('is-target');
  ui.stageWrap.scrollIntoView({ behavior: 'smooth', block: 'start' });
  showSign();
}

// looping stick-figure demo of the target word: signer faces you by default, or mirror view
function showSign() {
  if (target === null) return;
  ui.tSignWrap.hidden = false;
  const mirror = signMirror !== settings.leftHanded;
  ui.tSignView.textContent = signMirror ? 'Mirror view — copy it like your reflection.' : 'The signer is facing you — their right hand is on your left.';
  ui.tSignFlip.textContent = signMirror ? 'Show facing view' : 'Show mirror view';
  playSign(ui.tSign, target, mirror).catch(() => { ui.tSignWrap.hidden = true; });
}

function judge(top) {
  score.tries++;
  const rank = top.indexOf(target);
  if (rank === 0) { score.hit++; ui.tMsg.textContent = 'সঠিক! Correct — the model recognised it.'; ui.tMsg.className = 'ok'; }
  else if (rank > 0) { score.top5++; ui.tMsg.textContent = `Close — it was #${rank + 1} in the top 5.`; ui.tMsg.className = 'near'; }
  else { ui.tMsg.textContent = `Not this time — it saw “${labels[top[0]].bn}”. Try again.`; ui.tMsg.className = 'miss'; }
  ui.tScore.textContent = `${score.hit} correct · ${score.top5} close · ${score.tries} tries`;
  ui.practice.classList.remove('pop'); void ui.practice.offsetWidth; ui.practice.classList.add('pop');
}

function flashCard(i) {
  const card = ui.vgrid.children[i];
  if (!card) return;
  card.classList.remove('hit'); void card.offsetWidth; card.classList.add('hit');
}

function buildVocab() {
  const counts = {};
  labels.forEach((w) => { counts[w.topic] = (counts[w.topic] || 0) + 1; });
  ui.vtopics.innerHTML = '';
  for (const [key, [en, bn]] of [['all', ['All words', 'সব শব্দ']], ...Object.entries(TOPICS)]) {
    const b = document.createElement('button');
    b.dataset.topic = key; b.className = key === vocabTopic ? 'on' : '';
    b.innerHTML = `<span></span> <small></small> <em>${key === 'all' ? labels.length : counts[key] || 0}</em>`;
    b.querySelector('span').textContent = en; b.querySelector('small').textContent = bn;
    b.onclick = () => { vocabTopic = key; ui.vtopics.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); filterVocab(); };
    ui.vtopics.appendChild(b);
  }
  const frag = document.createDocumentFragment();
  labels.forEach((w, i) => {
    const b = document.createElement('button');
    b.className = 'wcard'; b.dataset.topic = w.topic;
    b.dataset.search = `${w.id} ${w.bn} ${w.roman} ${w.en}`.toLowerCase();
    b.innerHTML = '<span class="wid"></span><span class="wbn"></span><span class="wro"></span><span class="wen"></span>';
    b.querySelector('.wid').textContent = w.id; b.querySelector('.wbn').textContent = w.bn;
    b.querySelector('.wro').textContent = same(w) ? w.en : w.roman; b.querySelector('.wen').textContent = same(w) ? '' : w.en;
    b.title = `Practise “${w.en}”`;
    b.onclick = () => setTarget(i);
    frag.appendChild(b);
  });
  ui.vgrid.replaceChildren(frag);
  filterVocab();
}

function filterVocab() {
  const q = ui.vsearch.value.trim().toLowerCase();
  let shown = 0;
  for (const c of ui.vgrid.children) {
    const ok = (vocabTopic === 'all' || c.dataset.topic === vocabTopic) && (!q || c.dataset.search.includes(q));
    c.hidden = !ok; shown += ok;
  }
  ui.vcount.textContent = shown === labels.length ? `${labels.length} words` : `${shown} of ${labels.length} words`;
}

const POSE_LINES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const HAND_LINES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

function draw(res, img) {
  const W = img.videoWidth, H = img.videoHeight;
  if (ui.canvas.width !== W || ui.canvas.height !== H) { ui.canvas.width = W; ui.canvas.height = H; }
  ctx.drawImage(img, 0, 0, W, H);
  const lw = Math.max(2, W / 320);
  const lines = (pts, pairs, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    for (const [a, b] of pairs) { ctx.moveTo(pts[a].x * W, pts[a].y * H); ctx.lineTo(pts[b].x * W, pts[b].y * H); }
    ctx.stroke();
    ctx.fillStyle = color;
    for (const p of pts) { ctx.beginPath(); ctx.arc(p.x * W, p.y * H, lw * 1.1, 0, 7); ctx.fill(); }
  };
  if (res.poseLandmarks) lines(res.poseLandmarks.slice(0, 25), POSE_LINES, 'rgba(255,255,255,.75)');
  if (res.leftHandLandmarks) lines(res.leftHandLandmarks, HAND_LINES, '#f59e0b');
  if (res.rightHandLandmarks) lines(res.rightHandLandmarks, HAND_LINES, '#22d3ee');
}

function setHands(l, r) { ui.handL.classList.toggle('on', l); ui.handR.classList.toggle('on', r); }
function setStatus(text, cls) { ui.status.textContent = text; ui.status.className = `badge ${cls || ''}`; }
function renderStats(aspect) {
  ui.stats.textContent = `tracker ${trackerDelegate} ${fps.toFixed(0)} fps · model ${modelMs ? modelMs.toFixed(0) + ' ms' : '—'} · x-scale ${xScale(aspect).toFixed(2)}`;
}
function showClear() { ui.stop.textContent = 'Clear'; ui.stop.disabled = false; }

// back to the empty start screen
function clearStage() {
  const v = ui.video;
  if (v.src.startsWith('blob:')) URL.revokeObjectURL(v.src);
  v.pause(); v.removeAttribute('src'); v.srcObject = null; v.load();
  ctx.clearRect(0, 0, ui.canvas.width, ui.canvas.height);
  ui.placeholder.hidden = false; ui.rec.hidden = true; setHands(false, false);
  resetState();
  ui.stop.textContent = 'Stop'; ui.stop.disabled = true;
  setStatus('Ready', 'ready');
}

function resetState(msg = 'Waiting for a sign') {
  buffer = []; kSamples = []; smooth = null; seg = { state: 'idle', handRun: 0, start: 0, lastHand: 0 }; lastFrameT = 0;
  pending.clear();          // drop results still in flight from the previous clip
  clearPrediction(msg);
}

function markLive(msg) {
  ui.pstate.textContent = 'Live · not final'; ui.pstate.className = 'live'; ui.pstate.hidden = false;
  ui.word.classList.add('provisional'); ui.top5.classList.add('provisional');
  ui.conf.textContent = msg;
}

function markFinal() {
  ui.pstate.textContent = 'Final answer'; ui.pstate.className = 'final'; ui.pstate.hidden = false;
  ui.word.classList.remove('provisional'); ui.top5.classList.remove('provisional');
}

function clearPrediction(msg) {
  ui.pstate.hidden = true; ui.word.classList.remove('provisional'); ui.top5.classList.remove('provisional');
  ui.word.textContent = '—'; ui.word.classList.add('unsure');
  ui.wordSub.textContent = ''; ui.wordId.hidden = true;
  ui.conf.textContent = msg; ui.top5.innerHTML = '';
}

function bindUI() {
  ui.start.onclick = startCamera;
  ui.stop.onclick = () => (running ? stopCamera() : clearStage());
  ui.upload.onclick = () => ui.file.click();
  ui.file.onchange = () => { const f = ui.file.files[0]; ui.file.value = ''; if (f) runUpload(f).catch((e) => setStatus(e.message, 'error')); };
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.onchange = () => {
    settings.mode = r.value; smooth = null; seg = { state: 'idle', handRun: 0, start: 0, lastHand: 0 }; ui.rec.hidden = true;
    ui.hint.dataset.mode = r.value;
    if (running) setStatus(r.value === 'auto' ? 'Raise your hands to sign' : 'Continuous recognition', 'ready');
  });
  $('opt-tta').onchange = (e) => { settings.tta = e.target.checked; };
  $('opt-left').onchange = (e) => { settings.leftHanded = e.target.checked; showSign(); };
  ui.tSign.onclick = showSign;
  ui.tSignFlip.onclick = () => { signMirror = !signMirror; localStorage.setItem('signMirror', signMirror ? '1' : '0'); showSign(); };
  $('opt-calib').onchange = (e) => { settings.calib = e.target.value; };
  $('opt-window').oninput = (e) => { settings.window = +e.target.value; $('opt-window-v').textContent = `${(+e.target.value).toFixed(1)} s`; };
  $('btn-clear').onclick = () => { ui.history.innerHTML = ''; };
  ui.vsearch.oninput = filterVocab;
  $('t-random').onclick = () => {
    const pool = [...ui.vgrid.children].map((c, i) => (c.hidden ? -1 : i)).filter((i) => i >= 0);
    const list = pool.length ? pool : labels.map((_, i) => i);
    setTarget(list[Math.floor(Math.random() * list.length)]);
  };
  $('t-clear').onclick = () => {
    target = null; ui.practice.classList.remove('active'); stopSign(); ui.tSignWrap.hidden = true;
    document.querySelectorAll('.wcard.is-target').forEach((e) => e.classList.remove('is-target'));
  };
}
