<script setup lang="ts">
import { computed, ref, useId } from 'vue'
import type { CountItem } from '@/data/fig3'
import { useInView } from '@/composables/useReveal'

const props = withDefaults(defineProps<{
  data: readonly CountItem[]
  color: string
  label: string
  idle: string
  labelTop?: number
  labelEvery?: number
  viewWidth?: number
  viewHeight?: number
  compact?: boolean
}>(), {
  labelTop: 999,
  labelEvery: 1,
  viewWidth: 420,
  viewHeight: 250,
  compact: false,
})

const W = props.viewWidth
const H = props.viewHeight
const M = { l: 32, r: 6, t: 24, b: 4 }
const PW = W - M.l - M.r
const PH = H - M.t - M.b

const { el, shown } = useInView<HTMLDivElement>({ margin: '0px 0px -8% 0px' })
const hovered = ref<CountItem | null>(null)
const gid = `bar-${useId()}`

const max = computed(() => Math.max(...props.data.map((d) => d.value)))
const min = computed(() => Math.min(...props.data.map((d) => d.value)))
const yMax = computed(() => Math.pow(10, Math.log10(max.value) + 0.08))
const yMin = computed(() => Math.pow(10, Math.log10(Math.max(1, min.value)) - 0.12))

const ticks = computed(() => {
  const out: number[] = []
  for (let e = Math.floor(Math.log10(yMin.value)); e <= Math.ceil(Math.log10(yMax.value)); e++) {
    const v = Math.pow(10, e)
    if (v >= yMin.value * 0.98 && v <= yMax.value * 1.02) out.push(v)
  }
  return out
})

const y = (v: number) => {
  const lo = Math.log10(yMin.value)
  const hi = Math.log10(yMax.value)
  return M.t + PH - ((Math.log10(v) - lo) / (hi - lo)) * PH
}

const step = computed(() => PW / props.data.length)
const barW = computed(() => Math.max(props.compact ? 1 : 3, step.value * 0.58))

const bars = computed(() =>
  props.data.map((d, i) => {
    const cx = M.l + step.value * (i + 0.5)
    const top = y(d.value)
    return {
      ...d,
      x: cx - 0.5,
      y: top,
      w: barW.value,
      h: Math.max(1.5, M.t + PH - top),
      cx,
      labelled: i < props.labelTop && i % props.labelEvery === 0,
    }
  }),
)

const compactNum = (v: number) => {
  if (v >= 1_000_000) return `${v / 1_000_000}M`
  if (v >= 1000) return `${v / 1000}k`
  return String(v)
}
const nf = new Intl.NumberFormat('en-US')
const display = computed(() => (hovered.value ? hovered.value.name : null))
</script>

<template>
  <div ref="el" class="chart" :class="{ 'chart--compact': compact, 'is-in': shown }">
    <div class="chart-readout" aria-live="polite">
      <template v-if="hovered">
        <i :style="{ background: color }" />
        <span class="ro-name">{{ hovered.name }}</span>
        <span class="ro-value">{{ nf.format(hovered.value) }}</span>
      </template>
      <template v-else>
        <span class="ro-idle">{{ idle }}</span>
      </template>
    </div>

    <svg :viewBox="`0 0 ${W} ${H}`" role="img" :aria-label="label">
      <defs>
        <linearGradient :id="gid" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" :stop-color="color" stop-opacity="0.95" />
          <stop offset="1" :stop-color="color" stop-opacity="0.52" />
        </linearGradient>
      </defs>
      <g>
        <line v-for="t in ticks" :key="`g${t}`" :x1="M.l" :x2="W - M.r" :y1="y(t)" :y2="y(t)" class="grid" />
        <text v-for="t in ticks" :key="`t${t}`" :x="M.l - 5" :y="y(t) + 2.6" text-anchor="end" class="tick">{{ compactNum(t) }}</text>
      </g>
      <line :x1="M.l" :x2="W - M.r" :y1="M.t + PH" :y2="M.t + PH" class="axis" />

      <g v-for="b in bars" :key="b.name">
        <rect class="bar" :x="b.x" :y="b.y" :width="b.w" :height="b.h" :fill="`url(#${gid})`" :rx="Math.min(2, b.w / 3)"
          @mouseenter="hovered = b" @mouseleave="hovered = null" @focus="hovered = b" @blur="hovered = null" />
      </g>
    </svg>
    <div class="chart-xlabels" aria-hidden="true">
      <span v-for="b in bars.filter((x) => x.labelled)" :key="b.name" class="xlab-out" :style="{ left: `${(b.cx / W) * 100}%` }">{{ b.name }}</span>
    </div>
  </div>
</template>

<style scoped>
.chart { width: 100%; }
.chart-readout { display: flex; align-items: baseline; gap: 0.4rem; height: 1.4rem; margin-bottom: 0.15rem; font-family: var(--ff-mono); font-size: var(--fs-mark); color: var(--ink-mute); }
.chart-readout i { width: 6px; height: 6px; border-radius: 1px; flex: none; align-self: center; }
.ro-name { color: var(--ink); font-weight: 500; }
.ro-value { margin-left: auto; color: var(--ink); font-variant-numeric: tabular-nums; }
.ro-idle { color: var(--ink-mute); }
svg { display: block; width: 100%; height: auto; overflow: visible; }
.grid { stroke: var(--line); stroke-width: 1; }
.axis { stroke: var(--line-strong); stroke-width: 1; }
.tick { fill: var(--ink-mute); font-family: var(--ff-mono); font-size: 7.6px; }
.xlab { fill: var(--ink-body); font-size: 9.2px; font-family: var(--ff-sans); letter-spacing: -0.01em; }
.bar { cursor: pointer; transform: scaleY(0); transform-box: fill-box; transform-origin: center bottom; transition: transform 0.72s cubic-bezier(0.16, 1, 0.3, 1), opacity 160ms ease, filter 160ms ease; opacity: 0.9; }
.is-in .bar { transform: scaleY(1); }
.bar:hover, .bar:focus-visible { opacity: 1; filter: brightness(1.08); }
.chart--compact .tick { font-size: 13px; }
.chart-xlabels { position: relative; height: 3.2rem; margin-top: 0.05rem; overflow: visible; pointer-events: none; }
.xlab-out { position: absolute; top: 0; transform: translateX(-100%) rotate(-45deg); transform-origin: top right; font-family: var(--ff-sans); font-size: 9.2px; line-height: 1.15; letter-spacing: -0.01em; color: var(--ink-body); white-space: nowrap; text-align: right; }
@media (prefers-reduced-motion: reduce) {
  .bar { transform: none; transition: none; }
}
</style>
