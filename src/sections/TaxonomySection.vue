<script setup lang="ts">
import { onBeforeUnmount, ref } from 'vue'
import { DEMOS, TAXONOMY } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'
import FigCaption from '@/components/FigCaption.vue'
import TaskDistributions from '@/components/TaskDistributions.vue'

const { t } = useI18n()
const active = ref<string | null>(null)
const videos = ref<Record<string, HTMLVideoElement | null>>({})

function bind(el: unknown, id: string) {
  videos.value[id] = (el as HTMLVideoElement | null) ?? null
}

function playDemo(id: string) {
  const target = videos.value[id]
  if (!target) return
  for (const [key, v] of Object.entries(videos.value)) {
    if (v && key !== id) { v.pause(); v.currentTime = 0 }
  }
  if (target.paused) {
    target.currentTime = 0
    void target.play().catch(() => {})
    active.value = id
  }
}
function resetDemo() {
  for (const v of Object.values(videos.value)) {
    if (!v) continue
    v.pause()
    v.currentTime = 0
  }
  active.value = null
}

const demoFor = (row: string, col: string) => DEMOS.find((d) => d.row === row && d.col === col)
const rows = TAXONOMY.rows.map((row) => ({
  ...row,
  cells: TAXONOMY.cols.map((col) => ({ col, demo: demoFor(row.id, col.id) })),
}))

onBeforeUnmount(resetDemo)
</script>

<template>
  <div id="task-taxonomy" class="task-taxonomy">
      <SectionHead :num="TAXONOMY.num" :label="TAXONOMY.label" :title="TAXONOMY.title" :lead="TAXONOMY.lead">
        <div class="taxstats">
          <span v-for="s in TAXONOMY.stats" :key="s.label.en" class="taxstats__item">
            <b>{{ s.value }}</b>{{ t(s.label) }}
          </span>
        </div>
      </SectionHead>

      <TaskDistributions />

      <figure class="fig">
        <FigCaption n="03" :title="{ en: 'The task grid, with six representative demonstrations', zh: '任务网格，附六个代表性演示' }"
          :aside="{ en: 'HOVER A TILE TO PLAY', zh: '悬停卡片播放' }" />

        <div class="matrix">
          <div class="matrix__corner">
            <span class="matrix__corner-n">2 × 3</span>
            <span class="matrix__axis">{{ t({ en: 'Coordination', zh: '协调性' }) }} ↓</span>
            <span class="matrix__axis">{{ t({ en: 'Objects', zh: '物体' }) }} →</span>
          </div>
          <div v-for="col in TAXONOMY.cols" :key="col.id" class="matrix__col">
            <p class="matrix__colname">{{ t(col.label) }}</p>
            <p class="matrix__colsub">{{ t(col.sub) }}</p>
          </div>

          <template v-for="row in rows" :key="row.id">
            <div class="matrix__row">
              <p class="matrix__rowname">{{ t(row.label) }}</p>
              <p class="matrix__rowsub">{{ t(row.sub) }}</p>
            </div>
            <div v-for="cell in row.cells" :key="row.id + cell.col.id" class="matrix__cell">
              <div v-if="cell.demo" class="demo" :data-playing="active === cell.demo.id"
                tabindex="0" role="group"
                :aria-label="`${t(cell.demo.task)} — ${t({ en: 'hover or focus to play', zh: '悬停或聚焦播放' })}`"
                @mouseenter="playDemo(cell.demo.id)" @focusin="playDemo(cell.demo.id)"
                @mouseleave="resetDemo" @focusout="resetDemo">
                <div class="demo__tile">
                  <video
                    :ref="(el) => cell.demo && bind(el, cell.demo.id)"
                    class="demo__video"
                    :src="cell.demo.video"
                    :poster="cell.demo.poster"
                    muted
                    loop
                    playsinline
                    preload="none"
                  />
                  <span class="demo__shade" aria-hidden="true" />
                  <span class="demo__meta">
                    <span class="demo__task">{{ t(cell.demo.task) }}</span>
                    <span class="demo__note">{{ t(cell.demo.note) }}</span>
                  </span>
                </div>
              </div>
            </div>
          </template>
        </div>
        <p class="fig__note">
          <b>{{ t({ en: 'Not the whole corpus.', zh: '不是全部。' }) }}</b>
          {{ t({ en: 'The six tiles are representative tasks, one per cell. Each video is an excerpt of a real teleoperated demonstration from the release; the full task list contains 421 entries.', zh: '六个卡片是每格一项代表任务。每段视频都是发布数据中真实遥操作演示的节选；完整任务列表共 421 项。' }) }}
        </p>
      </figure>
  </div>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
.task-taxonomy { margin-top: clamp(1.6rem, 1.2rem + 1.4vw, 2.6rem); padding-top: clamp(1.2rem, 1rem + 1vw, 1.8rem); border-top: 1px solid var(--line); }
.taxstats { display: flex; flex-wrap: wrap; gap: 0.4rem 1.6rem; margin-top: 0.85rem; }
.taxstats__item { display: inline-flex; align-items: baseline; gap: 0.35rem; font-size: var(--fs-micro); color: var(--ink-mute); }
.taxstats__item b { font-family: var(--ff-display); font-size: 1.05rem; font-weight: 500; color: var(--ink); letter-spacing: -0.02em; }

.matrix { display: grid; grid-template-columns: 6.4rem repeat(3, minmax(0, 1fr)); gap: 0; background: var(--paper); border-top: 1px solid var(--line-strong); border-bottom: 1px solid var(--line-strong); }
.matrix__corner { background: var(--paper); padding: 0.6rem; display: flex; flex-direction: column; justify-content: space-between; gap: 0.5rem; border-bottom: 1px solid var(--line-strong); }
.matrix__corner-n { font-family: var(--ff-mono); font-size: var(--fs-tick); color: var(--c-accent); letter-spacing: 0.04em; }
.matrix__axis { font-family: var(--ff-mono); font-size: 0.5rem; line-height: 1.55; letter-spacing: 0.04em; text-transform: uppercase; color: var(--ink-soft); }
.matrix__col { background: var(--paper); padding: 0.6rem 0.65rem 0.55rem; border-bottom: 1px solid var(--line-strong); }
.matrix__colname { margin: 0; font-size: var(--fs-micro); font-weight: 600; color: var(--ink); }
.matrix__colsub { margin: 0.12rem 0 0; font-size: var(--fs-mark); color: var(--ink-mute); }
.matrix__row { background: var(--paper); padding: 0.7rem 0.6rem; border-bottom: 1px solid var(--line); }
.matrix__rowname { margin: 0; font-size: var(--fs-micro); font-weight: 600; color: var(--ink); line-height: 1.3; }
.matrix__rowsub { margin: 0.2rem 0 0; font-size: var(--fs-mark); color: var(--ink-mute); line-height: 1.35; }
.matrix__cell { background: var(--paper); padding: 0.55rem; border-bottom: 1px solid var(--line); }

.demo { height: 100%; }
.demo__tile { position: relative; display: block; width: 100%; height: 100%; background: var(--night); border-radius: var(--r-sm); overflow: hidden; aspect-ratio: 16 / 10; }
.demo__video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
.demo__shade { position: absolute; inset: 0; background: linear-gradient(180deg, rgba(10,16,22,0) 40%, rgba(10,16,22,.72) 100%); }
.demo__meta { position: absolute; left: 0.7rem; right: 0.7rem; bottom: 0.6rem; display: flex; flex-direction: column; gap: 0.1rem; color: #fff; }
.demo__task { font-size: var(--fs-small); font-weight: 600; letter-spacing: -0.01em; }
.demo__note { font-family: var(--ff-mono); font-size: 0.58rem; letter-spacing: 0.04em; text-transform: uppercase; color: rgba(255,255,255,.72); }
.demo[data-playing='true'] .demo__shade { background: linear-gradient(180deg, rgba(10,16,22,0) 62%, rgba(10,16,22,.62) 100%); }

@media (max-width: 820px) {
  .matrix { grid-template-columns: 5.2rem repeat(3, minmax(0, 1fr)); }
  .demo__tile { aspect-ratio: 4 / 3; }
}
@media (max-width: 640px) {
  .matrix { grid-template-columns: minmax(0, 1fr); }
  .matrix__corner { display: none; }
  .matrix__col { display: none; }
  .matrix__row { border-top: 1px solid var(--line); }
  .matrix__cell { padding: 0.45rem; }
  .demo__tile { aspect-ratio: 16 / 9; }
}
</style>
