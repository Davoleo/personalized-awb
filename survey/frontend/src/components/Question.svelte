<script>
    import { t } from '../i18n/i18n.svelte.js'
    import { getSample, getVariant, variantUrl, submitStep } from "../api/Session.svelte.js";
    import VariantGrid from "./VariantGrid.svelte";
    import SliderPanel from "./SliderPanel.svelte";
    import Preview from "./Preview.svelte";

    let { step } = $props();

    let selected = $state(null);
    let valueCct = $state(0);
    let submitting = $state(false);
    let error = $state(null);

    const shownAt = performance.now();
    let pickTimeMs = 0

    const sample = $derived(getSample(step.sample_id));

    // A,B,C in shuffled order via plan
    const variants = $derived(
        step.variant_order.map((id, i) => ({
            id,
            label: String.fromCharCode(65+i),
            url: variantUrl(step.sample_id, id),
            variant: getVariant(step.sample_id, id),
        })),
    );

    const selectedVariant = $derived(
        selected ? getVariant(step.sample_id, selected) : null,
    );

    const cct0 = $derived(selectedVariant?.cct0 ?? 0);
    const cctMin = $derived(Math.max(cct0-3000, 2000))
    const cctMax = $derived(Math.min(cct0+3000, 10000))
    const canAdjust = $derived(selectedVariant ? selectedVariant.id !== 'gt' : false);
    // 0.5 K tolerance: the slider snaps to 20 K steps, so a real move is >= 20 K;
    // ignoring <0.5 K guards against float drift when dragging back to the center.
    const adjusted = $derived(canAdjust && Math.abs(valueCct - cct0) >= 0.5);

    function pick(id) {
        if (id === selected) return;
        selected = id;
        pickTimeMs = Math.round(performance.now() - shownAt)
        valueCct = getVariant(step.sample_id, id).cct0;
    }

    async function confirm() {
        submitting = true;
        error = null;
        try {
            await submitStep({
                questionIndex: step.question_index,
                chosen: selected,
                responseTimeMs: pickTimeMs,
                adjustment: { cct: valueCct, confirmedAsIs: !adjusted },
            });
        } catch (e) {
            error = e.message + ' : ' + (e.detail ?? '');
            submitting = false;
        }
    }
</script>

<section class="card">
    <h2>{t(`question`)}</h2>
    <p class="hint">{t(`question.hint`)}</p>

    <VariantGrid variants={variants} {selected} onselect={pick} />

    {#if selectedVariant}
        <Preview sample={sample} variant={selectedVariant} cct={valueCct} />
    {/if}

    {#if selectedVariant && canAdjust}
        <SliderPanel bind:valueCct min={cctMin} max={cctMax} resetCct={cct0} />
    {/if}

    <p>
        <button type="button" class="primary" onclick={confirm} disabled={!selected || submitting}>
            {adjusted ? t('trial.confirm.adjusted') : t('trial.confirm.asis')}
        </button>
    </p>
    {#if !selected}<p class="hint">{t('trial.pick_first')}</p>{/if}
    {#if error}<p class="error">{error}</p>{/if}
</section>
