// worker.js — module Web Worker that renders frames for the CCT slider.
//
// Holds the (large) per-sample buffers and ships back Uint8ClampedArray frames.
// The render chain itself lives in render.js (pure, Node-testable); this worker is
// only the loader + message loop.
//
// Protocol
//   main -> worker { type: 'load', token, sampleId, width, height, linearUrl, metaUrl, mapsUrl, alphaUrl?, variant }
//     loads & caches the sample buffers (linear.f32.bin / meta.json / maps.json are cached by
//     sampleId, so switching variants within a sample does not re-fetch the 9 MB image), stores
//     the variant anchors (+ alpha map for local_blend), then acks with 'loaded'.
//   main -> worker { type: 'render', cct }
//     re-renders the current context at the given CCT.
//   worker -> main { type: 'loaded', token }
//   worker -> main { type: 'frame', token, data: Uint8ClampedArray }
//   worker -> main { type: 'error', token, message }
//
// `token` is echoed back so the main thread can drop stale responses from a previous sample.
// rAF coalescing (only the latest slider value renders) is done on the main thread; this
// worker processes each received 'render' in order.

import { parseMeta } from './cct.js';
import { loadHsm } from './hsm.js';
import { renderFrame } from './render.js';

// sampleId -> { width, height, linear: Float32Array, meta, hsm }
const sampleCache = new Map();

// current render context (set by 'load')
let current = null;

async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`fetch ${url}: ${res.status} ${res.statusText}`);
    return res.json();
}

async function fetchFloat32(url, count) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`fetch ${url}: ${res.status} ${res.statusText}`);
    const buf = await res.arrayBuffer();
    const arr = new Float32Array(buf);
    if (arr.length !== count) {
        throw new Error(`fetch ${url}: expected ${count} floats, got ${arr.length}`);
    }
    return arr;
}

function getOrLoadSample({ sampleId, width, height, linearUrl, metaUrl, mapsUrl }) {
    const cached = sampleCache.get(sampleId);
    if (cached) return cached;
    const pending = (async () => {
        const n = width * height;
        const [metaJson, mapsJson, linear] = await Promise.all([
            fetchJson(metaUrl),
            fetchJson(mapsUrl),
            fetchFloat32(linearUrl, n * 3),
        ]);
        const entry = { width, height, linear, meta: parseMeta(metaJson), hsm: loadHsm(mapsJson) };
        sampleCache.set(sampleId, entry);
        return entry;
    })();
    sampleCache.set(sampleId, pending); // cache the promise too, so concurrent loads await the same fetch
    return pending;
}

async function onLoad(msg) {
    const { token, sampleId, width, height, linearUrl, metaUrl, mapsUrl, alphaUrl, variant } = msg;
    const sample = await getOrLoadSample({ sampleId, width, height, linearUrl, metaUrl, mapsUrl });

    let alpha = null;
    if (alphaUrl) {
        alpha = await fetchFloat32(alphaUrl, width * height * variant.est_colors.length);
    }

    current = { ...sample, alpha, variant, token };
    postMessage({ type: 'loaded', token });
}

function postFrame(cct) {
    const { width, height, linear, meta, hsm, alpha, variant, token } = current;
    const data = renderFrame({ meta, hsm, linear, variant, alpha, cct, width, height });
    postMessage({ type: 'frame', token, cct, data }, [data.buffer]);
}

self.onmessage = async (e) => {
    const msg = e.data;
    try {
        if (msg.type === 'load') {
            await onLoad(msg);
        } else if (msg.type === 'render') {
            if (!current) throw new Error('render before load');
            postFrame(msg.cct);
        }
    } catch (err) {
        const token = current && current.token != null ? current.token : (msg && msg.token);
        postMessage({ type: 'error', token, message: String(err && err.message ? err.message : err) });
    }
};
