<script setup lang="ts">
import { computed } from 'vue'
import { NOTES, NAV, UI } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { READING_PROBE, useScrollSpy } from '@/composables/useScrollSpy'
import { useHeroVisible } from '@/composables/useHeroVisible'

const { t } = useI18n()
const heroVisible = useHeroVisible()
const ids = NAV.map((n) => n.id)
const { active } = useScrollSpy(ids, READING_PROBE)
const section = computed(() => NAV.find((n) => n.id === active.value) ?? NAV[0])
const notes = computed(() => NOTES[active.value] ?? [])
</script>

<template>
  <aside class="notes" :data-hidden="heroVisible ? 'true' : 'false'" :aria-label="t(UI.notesAria)">
    <p class="notes__label">{{ t(UI.notes) }}</p>
    <p class="notes__ctx mono">
      <span v-if="section.num" class="notes__num">{{ section.num }}</span>{{ t(section.label) }}
    </p>
    <dl :key="active" class="notes__list">
      <div v-for="note in notes" :key="note.term.en" class="notes__item">
        <dt class="notes__term">{{ t(note.term) }}</dt>
        <dd class="notes__gloss">{{ t(note.gloss) }}</dd>
      </div>
    </dl>
  </aside>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
.notes { position: fixed; right: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap))); top: calc(var(--nav-h) + 2.8rem); width: var(--toc-w); z-index: 40; transition: opacity var(--dur-3) var(--ease), transform var(--dur-3) var(--ease); }
.notes[data-hidden='true'] { opacity: 0; transform: translateY(-0.4rem); pointer-events: none; }
.notes__label { margin: 0 0 1rem; font-size: 0.72rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--ink-mute); }
.notes__ctx { display: flex; align-items: baseline; gap: 0.45em; margin: 0; padding-bottom: 0.6rem; border-bottom: 1px solid var(--line); font-size: var(--fs-tick); letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink-soft); }
.notes__num { color: var(--ink-mute); }
.notes__list { margin: 0.85rem 0 0; animation: notes-in var(--dur-2) var(--ease) both; }
@keyframes notes-in { from { opacity: 0; transform: translateY(2px); } to { opacity: 1; transform: none; } }
.notes__item + .notes__item { margin-top: 0.85rem; }
.notes__term { margin: 0 0 0.16rem; font-size: var(--fs-micro); font-weight: 620; letter-spacing: -0.005em; line-height: 1.4; color: var(--ink); }
.notes__gloss { margin: 0; font-size: var(--fs-micro); line-height: 1.55; color: var(--ink-soft); text-wrap: pretty; }
@media (max-width: 1359px) { .notes { display: none; } }
</style>
