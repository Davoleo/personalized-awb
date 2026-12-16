<script>
    import { onMount } from 'svelte';
    import { t } from '../i18n/i18n.svelte.js';
    import { loadSample, render, onMessage } from '../lib/awbClient.js';

    let { sample, variant, cct } = $props();

    let error = $state(null);
    let loaded = $state(false);
    let drawnCct = $state(null);

    const isStatic = $derived(variant.id === 'gt');
    const staticUrl = $derived(isStatic ? `/assets/${variant.path}` : null);
    // spinner shows until the canvas is displaying the requested CCT (covers initial
    // load + every re-render, and stays lit while a queued render is still landing).
    const rendering = $derived(!isStatic && (!loaded || cct !== drawnCct));

    // non-rendering bookkeeping (plain lets, captured by the message closure)
    let canvasEl;
    let myToken = 0;
    let rafId = null;

    function attachCanvas(node) {
        canvasEl = node;
    }

    function drawFrame(data, frameCct) {
        const ctx = canvasEl.getContext('2d');
        ctx.putImageData(new ImageData(data, sample.width, sample.height), 0, 0);
        drawnCct = frameCct;
    }

    function scheduleRender() {
        if (!loaded) return;
        if (rafId != null) return;
        rafId = requestAnimationFrame(() => {
            rafId = null;
            render(cct); // read the latest slider value at frame time (rAF coalescing)
        });
    }

    function handleMessage(msg) {
        if (msg.token !== myToken) return; // stale response from a previous sample/variant
        if (msg.type === 'loaded') {
            loaded = true;
            scheduleRender();
        } else if (msg.type === 'frame') {
            drawFrame(msg.data, msg.cct);
        } else if (msg.type === 'error') {
            error = msg.message;
        }
    }

    onMount(() => onMessage(handleMessage));

    // (re)load whenever the sample or variant changes (also runs on mount).
    $effect(() => {
        const v = variant;
        loaded = false;
        drawnCct = null;
        myToken = 0; // invalidate any in-flight frames from the previous variant
        if (v.id === 'gt') return;
        myToken = loadSample(sample, v);
    });

    // react to slider changes.
    $effect(() => {
        cct; // track
        if (variant.id === 'gt') return;
        scheduleRender();
    });
</script>

{#if isStatic}
    <img src={staticUrl} class="fit-horizontal" alt="" />
{:else}
    <div class="preview">
        <canvas use:attachCanvas width={sample.width} height={sample.height} class="fit-horizontal"></canvas>
        {#if rendering}
            <div class="overlay">
                <span class="badge">
                    <span class="spinner" aria-hidden="true"></span>
                    {t('common.rendering')}
                </span>
            </div>
        {/if}
    </div>
{/if}
{#if error}<p class="error">{error}</p>{/if}

<style>
    .fit-horizontal {
        width: 100%;
        height: auto;
        display: block;
    }
    .preview { position: relative; }
    .overlay {
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        pointer-events: none;
    }
    .badge {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0.75rem;
        background: rgba(0, 0, 0, 0.65);
        color: #fff;
        border-radius: 999px;
        font-size: 0.85rem;
    }
    .spinner {
        width: 1rem;
        height: 1rem;
        border: 2px solid rgba(255, 255, 255, 0.35);
        border-top-color: #fff;
        border-radius: 50%;
        animation: spin 0.7s linear infinite;
    }
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
</style>
