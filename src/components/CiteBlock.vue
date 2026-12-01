<script setup lang="ts">
import { onBeforeUnmount, ref } from 'vue'
import { CITATION } from '@/content'
import { useI18n } from '@/composables/useI18n'

const { t } = useI18n()
const copyState = ref<'idle' | 'done' | 'failed'>('idle')
let resetTimer = 0

function legacyCopy(text: string): boolean {
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  let ok = false
  try { ok = document.execCommand('copy') } catch { ok = false }
  document.body.removeChild(area)
  return ok
}

async function copyBibtex() {
  let ok = false
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(CITATION.bibtex)
      ok = true
    } else ok = legacyCopy(CITATION.bibtex)
  } catch { ok = legacyCopy(CITATION.bibtex) }
  copyState.value = ok ? 'done' : 'failed'
  clearTimeout(resetTimer)
  resetTimer = window.setTimeout(() => (copyState.value = 'idle'), 2000)
}
onBeforeUnmount(() => clearTimeout(resetTimer))
</script>

<template>
  <div class="cite">
    <div class="cite__head">
      <p class="cite__label mono">{{ t(CITATION.title) }}</p>
      <button class="cite__copy" type="button" :class="`is-${copyState}`"
        :aria-label="t({ en: 'Copy the BibTeX entry', zh: '复制 BibTeX' })" @click="copyBibtex">
        {{ copyState === 'done' ? t({ en: 'Copied', zh: '已复制' }) : copyState === 'failed' ? t({ en: 'Copy failed', zh: '复制失败' }) : t({ en: 'Copy BibTeX', zh: '复制 BibTeX' }) }}
      </button>
    </div>
    <pre class="cite__code">{{ CITATION.bibtex }}</pre>
  </div>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
.cite { border-top: 1px solid var(--line); }
.cite__head { display: flex; align-items: baseline; justify-content: space-between; gap: 0.75rem; margin-bottom: 0.6rem; padding-top: 0.9rem; }
.cite__label { margin: 0; font-size: var(--fs-tick); letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink-mute); }
.cite__copy { font: inherit; font-family: var(--ff-mono); font-size: var(--fs-tick); letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-soft); background: var(--paper); border: 1px solid var(--line-strong); border-radius: var(--r-xs); padding: 0.22rem 0.55rem; cursor: pointer; transition: color var(--dur) var(--ease), border-color var(--dur) var(--ease); }
.cite__copy:hover { color: var(--ink); border-color: var(--ink-mute); }
.cite__copy.is-done { color: var(--c-teal); border-color: var(--c-teal); }
.cite__copy.is-failed { color: var(--c-amber); border-color: var(--c-amber); }
.cite__code { max-height: none; overflow: visible; margin: 0; padding: 0.9rem 1rem; border: 0; border-top: 1px solid var(--line-strong); border-bottom: 1px solid var(--line-strong); border-radius: 0; background: var(--paper); font-family: var(--ff-mono); font-size: 0.72rem; line-height: 1.65; color: var(--ink-body); white-space: pre-wrap; overflow-wrap: anywhere; tab-size: 2; }
</style>
