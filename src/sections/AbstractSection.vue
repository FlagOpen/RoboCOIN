<script setup lang="ts">
import { ABSTRACT } from '@/content'
import { useI18n } from '@/composables/useI18n'
import RichText from '@/components/RichText.vue'

const { t, list } = useI18n()
</script>

<template>
  <section id="abstract" class="section abstract-sec">
    <div class="shell">
      <p class="section-num"><b>00</b> {{ t(ABSTRACT.title) }}</p>
      <h2 class="sr-only">{{ t(ABSTRACT.title) }}</h2>
      <div class="abstract__body">
        <p v-for="(para, i) in list(ABSTRACT.body)" :key="i"><RichText :text="para" /></p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.abstract-sec { border-top: 0; padding-block: clamp(2rem, 1.5rem + 2.2vw, 3.4rem); }
.abstract__body { max-width: none; }
.abstract__body p { font-size: var(--fs-lead); line-height: 1.64; color: var(--ink-body); }
.abstract__body p + p { margin-top: 0.9em; }
.abstract__body :deep(strong) { color: var(--ink); font-weight: 620; }
</style>
