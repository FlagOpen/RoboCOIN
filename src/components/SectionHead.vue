<script setup lang="ts">
import type { Bi } from '@/content'
import { useI18n } from '@/composables/useI18n'
import RichText from './RichText.vue'

defineProps<{ num: string; label: Bi; title: Bi; lead?: Bi }>()
const { t } = useI18n()
</script>

<template>
  <header class="sec-head">
    <p class="section-num"><b>{{ num }}</b>{{ t(label) }}</p>
    <h2 class="sec-head__title section__title">{{ t(title) }}</h2>
    <p v-if="lead" class="sec-head__lead"><RichText :text="t(lead)" /></p>
    <slot />
  </header>
</template>

<style scoped>
.sec-head { margin-bottom: clamp(1.4rem, 1rem + 1.5vw, 2.3rem); }
.sec-head__title { max-width: 26ch; font-size: var(--fs-h2); line-height: 1.16; }
.sec-head__lead { max-width: var(--prose-max); margin: 0.9rem 0 0; font-size: var(--fs-lead); line-height: 1.62; color: var(--ink-body); }
@media (max-width: 700px) { .sec-head__title { max-width: none; } }

/* Section 02 and sections 03–07: let headings and lead copy reach the right edge before wrapping. */
:global(#distribution .sec-head__title),
:global(#distribution .sec-head__lead),
:global(#pyramid .sec-head__title),
:global(#comparison .sec-head__title),
:global(#framework .sec-head__title),
:global(#community .sec-head__title),
:global(#usage .sec-head__title),
:global(#release .sec-head__title),
:global(#pyramid .sec-head__lead),
:global(#comparison .sec-head__lead),
:global(#framework .sec-head__lead),
:global(#community .sec-head__lead),
:global(#usage .sec-head__lead),
:global(#release .sec-head__lead) {
  max-width: none;
}
</style>
