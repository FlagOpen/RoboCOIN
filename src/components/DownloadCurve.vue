<script setup lang="ts">
import { computed, ref } from 'vue'
import { useI18n } from '@/composables/useI18n'
import PanelHead from './PanelHead.vue'
import snapshotJson from '@/data/downloads.json'

interface Snapshot {
  asOf: string
  total: number
  repos: number
  series: [string, number][]
}

const snapshot = snapshotJson as unknown as Snapshot
const { t } = useI18n()

const W = 260
const H = 150
const PAD = 8

const compact = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : `${n}`

const chart = computed(() => {
  const series = snapshot.series
  const t0 = Date.parse(series[0][0])
  const t1 = Date.parse(series[series.length - 1][0])
  const span = t1 - t0 || 1
  const max = Math.max(...series.map(([, value]) => value))
  const points = series.map(([date, value]) => ({
    date,
    value,
    x: ((Date.parse(date) - t0) / span) * W,
    y: PAD + (1 - value / max) * (H - PAD * 2),
  }))
  const line = points.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
  return {
    points,
    line,
    area: `${line} L${W.toFixed(1)} ${H} L0 ${H} Z`,
    first: series[0][0],
    last: series[series.length - 1][0],
  }
})

const hovered = ref<number | null>(null)
const EMPTY = { date: '', value: 0, x: 0, y: 0 }
const point = () => (hovered.value === null ? EMPTY : chart.value.points[hovered.value] ?? EMPTY)

function onMove(event: PointerEvent) {
  const rect = (event.currentTarget as SVGElement).getBoundingClientRect()
  const x = ((event.clientX - rect.left) / rect.width) * W
  let best = 0
  chart.value.points.forEach((p, i) => {
    if (Math.abs(p.x - x) < Math.abs(chart.value.points[best].x - x)) best = i
  })
  hovered.value = best
}

const monthDay = (iso: string) => iso.slice(5)
const gained = computed(() => snapshot.total - snapshot.series[0][1])
</script>

<template>
  <section class="dcurve">
    <PanelHead :label="t({ en: 'Downloads', zh: '下载量' })" :note="t({ en: 'cumulative', zh: '累计' })" />

    <p class="dcurve__total">{{ compact(hovered === null ? snapshot.total : point().value) }}</p>
    <p class="dcurve__sub">
      {{ t({ en: `${snapshot.repos.toLocaleString('en-US')} datasets`, zh: `${snapshot.repos.toLocaleString('en-US')} 个数据集` }) }}
      <template v-if="hovered !== null"> · {{ point().date }}</template>
    </p>
    <p class="dcurve__gain">
      <span aria-hidden="true">▲</span> +{{ compact(gained) }} {{ t({ en: 'since', zh: '自' }) }} {{ monthDay(chart.first) }}
    </p>

    <svg
      class="dcurve__chart"
      :viewBox="`0 0 ${W} ${H}`"
      role="img"
      :aria-label="`RoboCOIN cumulative downloads, ${chart.first} to ${chart.last}`"
      @pointermove="onMove"
      @pointerleave="hovered = null"
    >
      <path class="dcurve__area" :d="chart.area" />
      <path class="dcurve__line" :d="chart.line" fill="none" />
      <template v-if="hovered !== null">
        <line class="dcurve__guide" :x1="point().x" y1="0" :x2="point().x" :y2="H" />
        <circle class="dcurve__dot" :cx="point().x" :cy="point().y" r="2.6" />
      </template>
    </svg>

    <footer class="dcurve__foot">
      <span>{{ monthDay(chart.first) }}</span>
      <span>{{ monthDay(chart.last) }}</span>
    </footer>
  </section>
</template>

<style scoped>
.dcurve {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-width: 0;
  color: var(--c-blue);
}

.dcurve__total {
  margin: 0.5rem 0 0;
  font-family: var(--ff-display);
  font-size: clamp(1.7rem, 1.4rem + 1vw, 2.1rem);
  font-weight: 500;
  line-height: 1;
  letter-spacing: -0.035em;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

.dcurve__sub {
  margin: 0.28rem 0 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.02em;
  color: var(--ink-mute);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.dcurve__gain {
  margin: 0.3rem 0 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.02em;
  color: var(--c-blue);
  white-space: nowrap;
}

.dcurve__gain span {
  font-size: 0.8em;
}

.dcurve__chart {
  display: block;
  width: 100%;
  height: auto;
  margin-top: 0.55rem;
  overflow: visible;
  touch-action: pan-y;
}

.dcurve__area {
  fill: currentColor;
  opacity: 0.1;
}

.dcurve__line {
  stroke: currentColor;
  stroke-width: 1.4;
  stroke-linejoin: round;
  stroke-linecap: round;
}

.dcurve__guide {
  stroke: var(--line-strong);
  stroke-width: 1;
  stroke-dasharray: 2 2;
}

.dcurve__dot {
  fill: currentColor;
  stroke: var(--paper);
  stroke-width: 1.4;
}

.dcurve__foot {
  margin-top: auto;
  padding-top: 0.3rem;
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.03em;
  color: var(--ink-mute);
}
</style>
