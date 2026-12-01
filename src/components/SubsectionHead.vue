<script setup lang="ts">
import type { Bi } from '@/content'
import { useI18n } from '@/composables/useI18n'
import RichText from './RichText.vue'

defineProps<{ id?: string; num: string; label: Bi; lead?: Bi }>()
const { t } = useI18n()
</script>

<template>
  <header class="subhead">
    <h3 :id="id" class="subhead__title"><span>{{ num }}</span>{{ t(label) }}</h3>
    <p v-if="lead" class="subhead__lead"><RichText :text="t(lead)" /></p>
    <slot />
  </header>
</template>

<style scoped>
.subhead { margin: 0 0 0.95rem; }
.subhead__title { display: flex; align-items: baseline; gap: 0.55rem; margin: 0; font-size: clamp(1.05rem, 0.98rem + 0.35vw, 1.25rem); font-weight: 620; line-height: 1.25; letter-spacing: -0.02em; color: var(--ink); }
.subhead__title span { font-family: var(--ff-mono); font-size: var(--fs-tick); font-weight: 400; letter-spacing: 0.04em; color: var(--c-accent); }
.subhead__lead { max-width: none; margin: 0.55rem 0 0; font-size: var(--fs-lead); line-height: 1.62; color: var(--ink-body); }
</style>
