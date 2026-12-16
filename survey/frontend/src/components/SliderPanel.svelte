<script>
    import { t } from '../i18n/i18n.svelte.js'

    let { valueCct = $bindable(0), min, max, resetCct, disabled = false } = $props()

    function reset() {
        valueCct = resetCct;
    }
</script>

<div class="sliders">
    <p class="title">{t('slider.title')}</p>

    <label>
        <span>{t('slider.cct.left')}</span>
        <input type="range" min={min} max={max} step="20" bind:value={valueCct} {disabled} />
        <span>{t('slider.cct.right')}</span>
    </label>

    <p class="readout">{t('slider.cct.value', { cct: Math.round(valueCct) })}</p>

    <button type="button" onclick={reset} {disabled}>{t('slider.reset')}</button>
</div>

<style>
    .sliders { margin: 1rem 0; }
    .title { font-weight: 600; margin: 0 0 0.5rem;}
    .readout { text-align: center; margin: 0 0 0.5rem; font-variant-numeric: tabular-nums; }
    label {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.5rem;
    }
    label span { flex: 0 0 7rem; }
    label span:last-child { text-align: right; }
    label input {flex: 1; min-width: 0}

    /* column orientation on small screen */
    @media (max-width: 560px) {
        label { flex-direction: column; align-items: stretch; gap: 0.15rem}
        label span { flex: none }
        label span:last-child {text-align: left;}
    }
</style>
