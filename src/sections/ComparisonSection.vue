<script setup lang="ts">
import { COMPARISON } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'
import FigCaption from '@/components/FigCaption.vue'

const { t } = useI18n()
const C = COMPARISON.cells
type CellKey = keyof typeof C
const label = (key: string) => (key in C ? t(C[key as CellKey]) : key)
const headers = COMPARISON.headers
</script>

<template>
  <section id="comparison" class="section">
    <div class="shell">
      <SectionHead :num="COMPARISON.num" :label="COMPARISON.label" :title="COMPARISON.title" :lead="COMPARISON.lead" />

      <figure class="fig cmp__fig">
        <FigCaption n="05" :title="{ en: 'Real-world robot manipulation datasets', zh: '真实世界机器人操作数据集' }"
          :aside="{ en: '14 DATASETS · 1 HIERARCHY', zh: '14 个数据集 · 1 套层级' }" />
        <p class="cmp__hint">{{ t({ en: 'Scroll the table horizontally to see every column →', zh: '横向滑动表格以查看全部列 →' }) }}</p>
        <div class="tablewrap">
          <table class="cmp">
            <thead>
              <tr>
                <th scope="col" class="cmp__data">{{ t(headers.dataset) }}</th>
                <th scope="col">{{ t(headers.arm) }}</th>
                <th scope="col" class="cmp__num">{{ t(headers.embodiment) }}</th>
                <th scope="col" class="cmp__num">{{ t(headers.trajectory) }}</th>
                <th scope="col" class="cmp__num">{{ t(headers.task) }}</th>
                <th scope="col" class="cmp__num">{{ t(headers.skill) }}</th>
                <th scope="col" class="cmp__center">{{ t(headers.dexterous) }}</th>
                <th scope="col" class="cmp__center">{{ t(headers.annotation) }}</th>
                <th scope="col">{{ t(headers.collection) }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in COMPARISON.rows" :key="row.name" :class="{ 'is-ours': 'ours' in row && row.ours }">
                <th scope="row" class="cmp__data">{{ row.name }}</th>
                <td>{{ label(row.arm) }}</td>
                <td class="cmp__num">{{ row.bodies }}</td>
                <td class="cmp__num">{{ row.traj }}</td>
                <td class="cmp__num">{{ label(row.tasks) }}</td>
                <td class="cmp__num">{{ label(row.skills) }}</td>
                <td class="cmp__center"><span class="mark" :data-yes="row.dexterous === 'yes'">{{ row.dexterous === 'yes' ? '●' : '—' }}</span></td>
                <td class="cmp__center"><span class="ann" :data-kind="row.annotation">{{ label(row.annotation) }}</span></td>
                <td>{{ label(row.collection) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="fig__note">{{ t(COMPARISON.note) }}</p>
      </figure>

      <div class="takeaway">
        <p class="takeaway__k">{{ t({ en: 'What the table says', zh: '表格说明了什么' }) }}</p>
        <div class="takeaway__grid">
          <p><b>15</b>{{ t({ en: 'real embodiments — more than any other corpus in the table.', zh: '种真实本体，多于表中任何其他语料库。' }) }}</p>
          <p><b>1</b>{{ t({ en: 'dataset with hierarchical trajectory, segment and frame labels.', zh: '个同时提供轨迹、片段与帧级标注的数据集。' }) }}</p>
          <p><b>36</b>{{ t({ en: 'action verbs shared across platforms, from grasp to unfold.', zh: '个跨平台共享的动作动词，从抓取到展开。' }) }}</p>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.cmp__fig { margin-top: 0.2rem; }
.cmp__hint { display: none; margin: 0 0 0.4rem; font-family: var(--ff-mono); font-size: var(--fs-tick); color: var(--ink-mute); }
@media (max-width: 760px) { .cmp__hint { display: block; } }
.tablewrap { overflow-x: auto; border: 1px solid var(--line); border-radius: var(--r-md); background: var(--paper); }
.cmp { width: 100%; min-width: 760px; border-collapse: collapse; font-size: 0.72rem; }
.cmp th, .cmp td { padding: 0.44rem 0.42rem; text-align: left; border-bottom: 1px solid var(--line); vertical-align: middle; }
.cmp thead th { position: sticky; top: 0; background: var(--surface-2); font-family: var(--ff-mono); font-weight: 500; font-size: 0.55rem; letter-spacing: 0.07em; text-transform: uppercase; color: var(--ink-soft); border-bottom: 1px solid var(--line-strong); white-space: nowrap; z-index: 1; }
.cmp tbody tr:last-child th, .cmp tbody tr:last-child td { border-bottom: 0; }
.cmp tbody tr:hover { background: var(--surface-2); }
.cmp__data { min-width: 8rem; }
.cmp tbody th.cmp__data { font-weight: 500; color: var(--ink); font-size: 0.7rem; white-space: nowrap; }
.cmp__num { text-align: right !important; font-family: var(--ff-mono); font-variant-numeric: tabular-nums; color: var(--ink-body); white-space: nowrap; }
.cmp td:last-child { min-width: 7rem; white-space: normal; line-height: 1.35; }
.cmp__center { text-align: center !important; white-space: nowrap; }
.mark { color: var(--ink-mute); font-size: 0.55rem; }
.mark[data-yes='true'] { color: var(--c-teal); }
.ann { display: inline-block; padding: 0.1rem 0.32rem; border: 1px solid var(--line); border-radius: 2px; font-size: 0.62rem; color: var(--ink-soft); }
.ann[data-kind='hierarchical'] { border-color: var(--c-accent); color: var(--c-accent); background: var(--t-accent); }
.cmp tbody tr.is-ours { background: color-mix(in srgb, var(--t-accent) 70%, transparent); }
.cmp tbody tr.is-ours:hover { background: var(--t-accent); }
.cmp tbody tr.is-ours th, .cmp tbody tr.is-ours td { color: var(--ink); }
.cmp tbody tr.is-ours th.cmp__data { font-weight: 650; }
.takeaway { margin-top: clamp(1.5rem, 1.2rem + 1.4vw, 2.2rem); padding-top: 1rem; border-top: 1px solid var(--line); }
.takeaway__k { margin: 0 0 0.7rem; font-family: var(--ff-mono); font-size: var(--fs-tick); letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-soft); }
.takeaway__grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.2rem; }
.takeaway__grid p { margin: 0; font-size: var(--fs-micro); line-height: 1.55; color: var(--ink-soft); }
.takeaway__grid b { display: block; font-family: var(--ff-display); font-size: 1.35rem; font-weight: 500; color: var(--ink); letter-spacing: -0.02em; margin-bottom: 0.1rem; }
@media (max-width: 760px) { .takeaway__grid { grid-template-columns: minmax(0, 1fr); gap: 0.8rem; } }
</style>
