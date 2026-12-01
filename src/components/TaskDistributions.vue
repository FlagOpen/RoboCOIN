<script setup lang="ts">
import { computed } from 'vue'
import { ACTION_DATA, ACTION_TOTALS, OBJECT_DATA, OBJECT_TOTALS } from '@/data/fig3'
import { useI18n } from '@/composables/useI18n'
import LogBarChart from '@/components/LogBarChart.vue'

const { t } = useI18n()

const actionCats = [
  { id: 'low', label: { en: 'Low collaboration', zh: '低协调性' }, color: '#6267c4', data: ACTION_DATA.low, total: ACTION_TOTALS.low, all: ACTION_DATA.low.length },
  { id: 'high', label: { en: 'High collaboration', zh: '高协调性' }, color: '#c96450', data: ACTION_DATA.high, total: ACTION_TOTALS.high, all: ACTION_DATA.high.length },
] as const

const objectTotal = computed(() => Object.values(OBJECT_TOTALS).reduce((n, v) => n + v.tags, 0))
const objectCats = computed(() => {
  const defs = [
    { id: 'rigid' as const, label: { en: 'Rigid', zh: '刚性' }, color: '#4a82b8', data: OBJECT_DATA.rigid },
    { id: 'hinged' as const, label: { en: 'Hinged', zh: '铰链' }, color: '#c98f36', data: OBJECT_DATA.hinged },
    { id: 'deformable' as const, label: { en: 'Deformable', zh: '可变形' }, color: '#c96452', data: OBJECT_DATA.deformable },
  ]
  return defs.map((d) => ({
    ...d,
    data: d.data,
    classes: OBJECT_TOTALS[d.id].classes,
    labelEvery: d.id === 'rigid' ? 10 : d.id === 'hinged' ? 3 : 6,
    viewWidth: d.id === 'rigid' ? 924 : d.id === 'hinged' ? 94.5 : 336,
    share: (OBJECT_TOTALS[d.id].tags / objectTotal.value) * 100,
    total: OBJECT_TOTALS[d.id].tags,
  }))
})
const pct = (n: number) => `${n.toFixed(1)}%`
const nf = new Intl.NumberFormat('en-US')
</script>

<template>
  <div class="taskdist">
    <section id="task-actions" class="dp dp--actions" aria-labelledby="task-actions-title">
      <header class="dp__head">
        <p id="task-actions-title" class="dp__title"><span>c</span>{{ t({ en: 'Action distribution', zh: '动作分布' }) }}</p>
        <p class="dp__note">{{ t({ en: 'all verb types · log scale · hover to inspect', zh: '全部动词类别 · 对数刻度 · 悬停查看' }) }}</p>
      </header>
      <div class="twocharts">
        <div v-for="a in actionCats" :key="a.id" class="chartpanel">
          <div class="charthead">
            <p class="charttitle" :style="{ color: a.color }">{{ t(a.label) }}</p>
          </div>
          <LogBarChart :data="a.data" :color="a.color" :view-height="156" :idle="t({ en: 'Hover a bar to inspect', zh: '悬停查看数值' })"
            :label="t({ en: `All action tags for ${a.label.en}, logarithmic scale.`, zh: `${a.label.zh}下全部动作标签，对数刻度。` })" />
        </div>
      </div>
      <div class="actionnotes">
        <p v-for="a in actionCats" :key="`note-${a.id}`" class="actionnote">{{ t({ en: `all ${a.all} verbs`, zh: `全部 ${a.all} 类动词` }) }} · {{ nf.format(a.total) }} {{ t({ en: 'tags', zh: '次标签' }) }}</p>
      </div>
    </section>

    <section id="task-objects" class="dp dp--objects" aria-labelledby="task-objects-title">
      <header class="dp__head">
        <p id="task-objects-title" class="dp__title"><span>d</span>{{ t({ en: 'Object distribution', zh: '物体分布' }) }}</p>
        <p class="dp__note">{{ t({ en: 'all classes per material · log scale · hover to inspect', zh: '每种材质的全部类别 · 对数刻度 · 悬停查看' }) }}</p>
      </header>
      <div class="threecharts">
        <div v-for="o in objectCats" :key="o.id" class="objpanel">
          <div class="objhead">
            <p class="objname" :style="{ color: o.color }">{{ t(o.label) }}</p>
            <p class="objshare">{{ pct(o.share) }}</p>
          </div>
          <LogBarChart compact :data="o.data" :color="o.color" :idle="t({ en: 'Hover a bar', zh: '悬停查看' })" :label-every="o.labelEvery" :view-width="o.viewWidth"
            :label="t({ en: `All ${o.label.en.toLowerCase()} tags by count, logarithmic scale.`, zh: `${o.label.zh}按标签次数排序的全部类别，对数刻度。` })" />
        </div>
      </div>
      <div class="objnotes">
        <p v-for="o in objectCats" :key="`note-${o.id}`" class="objnote">
          <template v-if="o.id === 'hinged'">{{ t({ en: `${o.classes} classes`, zh: `${o.classes} 类` }) }} · {{ nf.format(o.total) }} {{ t({ en: 'tags', zh: '标签' }) }}</template>
          <template v-else>{{ t({ en: `all ${o.classes} classes`, zh: `全部 ${o.classes} 类` }) }} · {{ nf.format(o.total) }} {{ t({ en: 'tags', zh: '次标签' }) }}</template>
        </p>
      </div>
    </section>
  </div>
</template>

<style scoped>
.taskdist { margin-top: clamp(1.4rem, 1.1rem + 1.2vw, 2.2rem); }
.dp { padding: clamp(0.9rem, 0.7rem + 0.8vw, 1.35rem) 0 clamp(1rem, 0.8rem + 1vw, 1.5rem); border-top: 1px solid var(--line); }
.dp__head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0.25rem 1rem; margin-bottom: 0.55rem; }
.dp__title { display: flex; align-items: baseline; gap: 0.45rem; margin: 0; font-size: var(--fs-small); font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
.dp__title span { font-family: var(--ff-mono); font-size: var(--fs-tick); font-weight: 400; color: var(--c-accent); }
.dp__note { margin: 0; font-family: var(--ff-mono); font-size: var(--fs-tick); color: var(--ink-mute); letter-spacing: 0.02em; text-align: right; }
.twocharts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: clamp(1rem, 0.8rem + 1vw, 1.6rem); align-items: start; }
.chartpanel { min-width: 0; }
.charthead { display: flex; align-items: baseline; justify-content: space-between; gap: 0.6rem; margin: 0 0 0.25rem; }
.charttitle { margin: 0; font-size: var(--fs-micro); font-weight: 600; letter-spacing: -0.01em; }
.actionnotes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: clamp(1rem, 0.8rem + 1vw, 1.6rem); margin-top: 0.05rem; }
.actionnote { margin: 0; justify-self: center; white-space: nowrap; font-family: var(--ff-mono); font-size: 9px; line-height: 1.5; color: var(--ink-mute); letter-spacing: 0.02em; }
.threecharts { display: grid; grid-template-columns: minmax(0, 2.2fr) minmax(0, 0.225fr) minmax(0, 0.8fr); gap: clamp(0.45rem, 0.35rem + 0.4vw, 0.7rem); align-items: stretch; }
.objpanel { min-width: 0; display: flex; flex-direction: column; }
.objhead { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.1rem; margin-bottom: 0.1rem; white-space: nowrap; }
.objname { margin: 0; font-size: 11px; font-weight: 600; letter-spacing: -0.02em; }
.objshare { margin: 0; font-family: var(--ff-mono); font-size: 9px; color: var(--ink-mute); }
.objnotes { display: grid; grid-template-columns: minmax(0, 2.2fr) minmax(0, 0.225fr) minmax(0, 0.8fr); gap: clamp(0.45rem, 0.35rem + 0.4vw, 0.7rem); margin-top: 0.05rem; }
.objnote { margin: 0; justify-self: center; white-space: nowrap; font-family: var(--ff-mono); font-size: 9px; line-height: 1.5; color: var(--ink-mute); letter-spacing: 0.02em; }
.objnote:last-child { justify-self: end; }
@media (max-width: 860px) {
  .twocharts { grid-template-columns: minmax(0, 1fr); }
  .actionnotes { grid-template-columns: minmax(0, 1fr); justify-items: start; gap: 0.25rem; }
  .actionnote { justify-self: start; }
  .threecharts { grid-template-columns: minmax(0, 1fr); }
  .objnotes { grid-template-columns: minmax(0, 1fr); justify-items: start; gap: 0.25rem; }
  .objnote { justify-self: start; }
  .dp__head { display: block; }
  .dp__note { text-align: left; margin-top: 0.25rem; }
}
</style>
