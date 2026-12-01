<script setup lang="ts">
import { MOTIVATION } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'
import FigCaption from '@/components/FigCaption.vue'

const { t } = useI18n()
const FIG = MOTIVATION.figure
</script>

<template>
  <section id="motivation" class="section">
    <div class="shell">
      <SectionHead :num="MOTIVATION.num" :label="MOTIVATION.label" :title="MOTIVATION.title" :lead="MOTIVATION.lead" />

      <figure class="fig mot__fig">
        <FigCaption :n="FIG.num" :title="FIG.title" :aside="FIG.tags" />
        <ol class="evo">
          <li v-for="step in FIG.steps" :key="step.n" class="evo__step" :class="{ 'evo__step--now': 'now' in step && step.now }">
            <div class="evo__head">
              <span class="evo__n">{{ step.n }}</span>
              <span class="evo__label">{{ t(step.label) }}</span>
            </div>
            <p class="evo__axis">{{ t(step.axis) }}</p>
            <p class="evo__note">{{ t(step.note) }}</p>
            <ul class="evo__tags">
              <li v-for="tag in step.tags" :key="tag.en">{{ t(tag) }}</li>
            </ul>
          </li>
        </ol>
        <p class="fig__note">
          <b>{{ t({ en: 'Reading the figure.', zh: '读图。' }) }}</b>
          {{ t({ en: 'Each generation adds one axis. The last is not more data; it is one schema that makes the bodies commensurable.', zh: '每一代补上一个维度。最后一步不是更多数据，而是一套让不同本体可通约的模式。' }) }}
        </p>
      </figure>

    </div>
  </section>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
:deep(.sec-head__title) { max-width: none !important; text-wrap: wrap; }
:deep(.sec-head__lead) { max-width: none; }
.mot__fig :deep(.fig__note) { max-width: none; }

.mot__fig { margin-top: clamp(1.5rem, 1.1rem + 1.4vw, 2.4rem); }
.evo { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid var(--line-strong); }
.evo__step { position: relative; min-width: 0; padding: 1rem 1rem 1.1rem 0; border-right: 1px solid var(--line); }
.evo__step + .evo__step { padding-left: 1rem; }
.evo__step:last-child { border-right: 0; padding-right: 0; }
.evo__step::before { content: ''; position: absolute; top: -3.5px; left: 0; width: 6px; height: 6px; border-radius: 50%; background: var(--line-strong); }
.evo__step + .evo__step::before { left: 1rem; }
.evo__step--now { background: color-mix(in srgb, var(--t-accent) 48%, transparent); }
.evo__step--now::before { background: var(--c-accent); }
.evo__head { display: flex; align-items: baseline; gap: 0.45rem; }
.evo__n { font-family: var(--ff-mono); font-size: var(--fs-mark); letter-spacing: 0.08em; color: var(--ink-mute); }
.evo__step--now .evo__n { color: var(--c-accent); }
.evo__label { font-size: var(--fs-micro); font-weight: 600; line-height: 1.3; color: var(--ink); min-height: 2.6em; }
.evo__axis { margin: 0.7rem 0 0.1rem; font-family: var(--ff-display); font-size: 1.02rem; line-height: 1.3; letter-spacing: -0.015em; color: var(--ink); min-height: 2.5em; }
.evo__note { margin: 0.35rem 0 0; font-size: var(--fs-tick); line-height: 1.6; color: var(--ink-mute); min-height: 4.8em; }
.evo__tags { list-style: none; display: flex; flex-wrap: wrap; gap: 0.25rem; margin: 0.65rem 0 0; padding: 0; }
.evo__tags li { padding: 0.12rem 0.3rem; border: 1px solid var(--line); border-radius: 2px; font-family: var(--ff-mono); font-size: 0.5rem; color: var(--ink-soft); background: color-mix(in srgb, var(--paper) 65%, transparent); }
.evo__step--now .evo__tags li { border-color: color-mix(in srgb, var(--c-accent) 32%, var(--line)); color: var(--c-accent); }


@media (max-width: 1000px) {
  .evo { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .evo__step:nth-child(2) { border-right: 0; }
  .evo__step:nth-child(3) { border-top: 1px solid var(--line); padding-left: 0; }
  .evo__step:nth-child(3)::before { left: 0; }
  .evo__step:nth-child(4) { border-top: 1px solid var(--line); border-right: 0; }
}
@media (max-width: 620px) {
  .evo { grid-template-columns: minmax(0, 1fr); }
  .evo__step, .evo__step + .evo__step { border-right: 0; border-top: 1px solid var(--line); padding: 0.85rem 0 0.9rem; }
  .evo__step:first-child { border-top: 0; padding-top: 1rem; }
  .evo__step::before, .evo__step + .evo__step::before { left: 0; }
  .evo__step:nth-child(4) { border-top: 1px solid var(--line); }
  .evo__label, .evo__note, .evo__axis { min-height: 0; }
}
</style>
