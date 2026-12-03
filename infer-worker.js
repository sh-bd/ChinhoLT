// ONNX Runtime Web inference worker: keeps the model runs off the main thread,
// so MediaPipe tracking and drawing stay smooth while a sign is being classified.
const ORT_VER = '1.31.1';
const ORT_DIST = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';

ort.env.wasm.wasmPaths = ORT_DIST;
// Threads need cross-origin isolation (COOP/COEP headers), which GitHub Pages cannot send -> 1 thread there.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const T = 16, FRAME = 75 * 4;
let session = null;

async function fetchWithProgress(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  // content-length is the compressed size on hosts that gzip, so it only drives the progress bar
  const reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) postMessage({ type: 'progress', loaded: Math.min(got, total), total });
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      const bytes = await fetchWithProgress(m.url);
      const t0 = performance.now();
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      // warm-up run (first run allocates and is several times slower)
      await session.run({ input: new ort.Tensor('float32', new Float32Array(T * FRAME), [1, T, 75, 4]) });
      postMessage({ type: 'ready', ms: performance.now() - t0, threads: ort.env.wasm.numThreads, mb: bytes.length / 1e6 });
    } else if (m.type === 'run') {
      const t0 = performance.now();
      const out = await session.run({ input: new ort.Tensor('float32', m.data, [m.batch, T, 75, 4]) });
      const probs = out.probs.data;
      postMessage({ type: 'result', id: m.id, probs, batch: m.batch, ms: performance.now() - t0 }, [probs.buffer]);
    }
  } catch (err) {
    postMessage({ type: 'error', id: m.id, message: String((err && err.message) || err) });
  }
};
