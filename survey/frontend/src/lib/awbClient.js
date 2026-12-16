// awbClient.js — singleton client for the frame-rendering Web Worker.
//
// The worker is created once and lives for the whole app lifetime so its per-sample
// buffer cache survives across questions (repeat samples don't re-fetch the 9 MB image).
// A monotonically increasing `token` tags each 'load' and its responses, letting a Preview
// drop stale frames that arrive after it was torn down.

let worker = null;
let token = 0;
let listener = null;

function ensureWorker() {
    if (!worker) {
        worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
        worker.onmessage = (e) => {
            if (listener) listener(e.data);
        };
    }
    return worker;
}

/** Register the message listener. Returns an unsubscribe function. */
export function onMessage(fn) {
    ensureWorker();
    listener = fn;
    return () => {
        if (listener === fn) listener = null;
    };
}

const assetUrl = (path) => `/assets/${path}`;

/**
 * Load a sample+variant into the worker and return the token for this load.
 * The worker caches the heavy buffers by sample.id and acks with { type:'loaded', token }.
 */
export function loadSample(sample, variant) {
    const t = ++token;
    ensureWorker().postMessage({
        type: 'load',
        token: t,
        sampleId: sample.id,
        width: sample.width,
        height: sample.height,
        linearUrl: assetUrl(sample.linear),
        metaUrl: assetUrl(sample.meta),
        mapsUrl: assetUrl(sample.maps),
        alphaUrl: variant.alpha ? assetUrl(variant.alpha) : null,
        variant,
    });
    return t;
}

/** Request a re-render of the current context at the given CCT. */
export function render(cct) {
    ensureWorker().postMessage({ type: 'render', cct });
}
