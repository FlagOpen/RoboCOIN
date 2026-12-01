<script setup lang="ts">
import { computed, ref } from 'vue'
import { SCENE_GROUPS, SCENES } from '@/content'
import type { Bi } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { useInView } from '@/composables/useReveal'

const { t } = useI18n()
const { el: root, shown } = useInView<HTMLDivElement>({ margin: '0px 0px -8% 0px' })

const GROUP_COLORS: Record<string, string> = {
  residential: '#3a63d8',
  commercial: '#d94f3d',
  working: '#1e9e7e',
}
const Y_MAX = 40
const TICKS = [0, 10, 20, 30, 40]

interface HoverItem {
  group: Bi
  label: Bi
  pct: number
  value: number
  color: string
}
const hovered = ref<HoverItem | null>(null)

const total = computed(() => SCENE_GROUPS.reduce((n, g) => n + g.items.reduce((m, i) => m + i.value, 0), 0))
const groups = computed(() =>
  SCENE_GROUPS.map((g) => {
    const count = g.items.reduce((n, i) => n + i.value, 0)
    return {
      ...g,
      pct: (count / total.value) * 100,
      color: GROUP_COLORS[g.id] ?? '#3a63d8',
      items: g.items.map((item, i) => ({
        ...item,
        pct: (item.value / total.value) * 100,
        color: GROUP_COLORS[g.id] ?? GROUP_COLORS.residential,
      })),
    }
  }),
)
const pct = (n: number) => `${n.toFixed(1)}%`
const height = (n: number) => `${Math.max(1, (n / Y_MAX) * 100)}%`
const nf = new Intl.NumberFormat('en-US')

function pick(g: (typeof groups.value)[number], item: (typeof g.items)[number]) {
  hovered.value = { group: g.label, label: item.label, pct: item.pct, value: item.value, color: item.color }
}
</script>

<template>
  <div ref="root" class="ribbon-wrap" :class="{ 'is-in': shown }" @mouseleave="hovered = null">
    <div class="chartscroll">
      <div class="chartbody">
        <div class="yaxis" aria-hidden="true">
          <span v-for="tick in TICKS" :key="tick" :style="{ bottom: `${(tick / Y_MAX) * 100}%` }">{{ tick }}%</span>
        </div>

        <div class="plot">
          <div class="gridlines" aria-hidden="true">
            <span v-for="tick in TICKS" :key="tick" :style="{ bottom: `${(tick / Y_MAX) * 100}%` }" />
          </div>

          <div class="groupheads">
            <p v-for="g in groups" :key="g.id" class="grouphead" :style="{ flexGrow: g.items.length, color: g.color }">
              {{ t(g.label) }}<b>{{ pct(g.pct) }}</b>
            </p>
          </div>

          <div class="ribbon-readout" aria-live="polite">
            <template v-if="hovered">
              <span class="ro-name">{{ t(hovered.label) }}</span>
              <span class="ro-value">{{ pct(hovered.pct) }} · {{ nf.format(hovered.value) }} {{ t({ en: 'tags', zh: '次标签' }) }}</span>
            </template>
            <template v-else>
              <span class="ro-idle">{{ t({ en: 'Hover, tap or tab through a bar to read its scene.', zh: '悬停、点击或用 Tab 遍历柱体，查看场景数据。' }) }}</span>
            </template>
          </div>

          <div class="groups">
            <div v-for="g in groups" :key="g.id" class="group" :style="{ flexGrow: g.items.length }">
              <div class="bars">
                <div v-for="(item, i) in g.items" :key="item.label.en" class="barcol"
                  :class="{ 'is-on': hovered?.label.en === item.label.en }" :style="{ '--h': height(item.pct) }">
                  <span v-if="item.pct >= 5" class="barval">{{ pct(item.pct) }}</span>
                  <button type="button" class="bar" :style="{ '--bar': item.color }"
                    :aria-label="`${t(item.label)} · ${pct(item.pct)}`"
                    @mouseenter="pick(g, item)" @focus="pick(g, item)" @click="pick(g, item)" />
                  <span class="barlabel">{{ t(item.label) }}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="scenestrip">
      <div class="scenestrip__head"><span>{{ t({ en: 'Scenes photographed for the release', zh: '本次发布的实拍场景' }) }}</span></div>
      <div class="scenestrip__grid">
        <figure v-for="s in SCENES" :key="s.id" class="thumb">
          <img :src="s.image" :alt="t(s.name)" loading="lazy" />
          <figcaption><span>{{ t(s.name) }}</span><em>{{ t(s.group) }}</em></figcaption>
        </figure>
      </div>
    </div>
  </div>
</template>

<style scoped>
.ribbon-wrap { width: 100%; }
.swipehint { display: none; margin: 0 0 0.4rem; font-family: var(--ff-mono); font-size: var(--fs-mark); letter-spacing: 0.02em; color: var(--ink-mute); }
.chartscroll { width: 100%; }
.chartbody { display: grid; grid-template-columns: 2.5rem minmax(0, 1fr); gap: 0.45rem; padding-bottom: 3.6rem; }
.yaxis { position: relative; height: 14rem; margin-top: 3.25rem; }
.yaxis span { position: absolute; right: 0; transform: translateY(50%); font-family: var(--ff-mono); font-size: var(--fs-tick); color: var(--ink-mute); }
.plot { position: relative; min-width: 0; }
.gridlines { position: absolute; left: 0; right: 0; top: 3.25rem; height: 14rem; pointer-events: none; }
.gridlines span { position: absolute; left: 0; right: 0; border-top: 1px solid var(--line); }
.gridlines span:first-child { border-top-style: solid; border-top-color: var(--line-strong); }
.groupheads { display: flex; align-items: flex-start; gap: clamp(0.7rem, 0.5rem + 1vw, 1.4rem); height: 1.7rem; }
.groups { display: flex; align-items: flex-start; gap: clamp(0.7rem, 0.5rem + 1vw, 1.4rem); }
.group { flex-basis: 0; min-width: 0; }
.grouphead { display: flex; align-items: baseline; gap: 0.35rem; flex-basis: 0; min-width: 0; height: 1.7rem; margin: 0; font-family: var(--ff-sans); font-size: var(--fs-micro); font-weight: 600; letter-spacing: -0.01em; white-space: nowrap; }
.grouphead b { margin-left: 0.35rem; font-family: var(--ff-mono); font-size: var(--fs-tick); font-weight: 400; color: var(--ink-mute); letter-spacing: 0.02em; }
.bars { display: flex; align-items: flex-end; gap: clamp(2px, 0.3vw, 5px); height: 14rem; }
.barcol { position: relative; flex: 1; height: 100%; min-width: 0; }
.bar { position: absolute; bottom: 0; left: 12%; width: 76%; height: var(--h); padding: 0; border: 0; border-radius: 2px 2px 0 0; cursor: pointer; background-color: var(--bar); background-image: linear-gradient(180deg, var(--bar) 0%, color-mix(in srgb, var(--bar) 74%, var(--paper)) 68%, var(--paper) 100%); transform: scaleY(0); transform-origin: center bottom; transition: transform .78s cubic-bezier(0.16,1,0.3,1), filter .16s ease;  }
.is-in .bar { transform: scaleY(1); }
.bar:hover, .bar:focus-visible, .barcol.is-on .bar { filter: brightness(1.13); outline: none; }
.bar:focus-visible { box-shadow: inset 0 0 0 2px var(--paper); }
.barval { position: absolute; bottom: calc(var(--h) + 4px); left: 0; right: 0; text-align: center; font-family: var(--ff-mono); font-size: var(--fs-mark); color: var(--ink-soft); transition: opacity .3s ease .5s; opacity: 0; }
.is-in .barval { opacity: 1; }
.barlabel { position: absolute; top: calc(100% + 0.4rem); right: 50%; transform-origin: top right; transform: rotate(-45deg); font-size: 9.2px; line-height: 1.15; color: var(--ink-soft); white-space: nowrap; text-align: right; }

.ribbon-readout { display: flex; align-items: baseline; gap: 0.4rem; height: 1.4rem; margin: 0 0 0.15rem; font-family: var(--ff-mono); font-size: var(--fs-mark); color: var(--ink-mute); }
.ro-name { color: var(--ink); font-weight: 500; }
.ro-value { margin-left: auto; color: var(--ink); font-variant-numeric: tabular-nums; }
.ro-idle { color: var(--ink-mute); }
.ro-enter-active, .ro-leave-active { transition: none; }

.scenestrip { margin-top: 0.25rem; padding-top: 0.55rem; border-top: 1px solid var(--line); }
.scenestrip__head { display: flex; align-items: baseline; justify-content: space-between; gap: 0.6rem; margin-bottom: 0.45rem; font-family: var(--ff-mono); font-size: 0.8rem; font-weight: 600; letter-spacing: 0.035em; text-transform: uppercase; color: var(--ink); }
.scenestrip__head span:last-child { color: var(--ink-mute); }
.scenestrip__grid { display: grid; grid-template-columns: repeat(9, minmax(0, 1fr)); gap: 0.4rem; }
.thumb { margin: 0; min-width: 0; }
.thumb img { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; border-radius: 3px; display: block; filter: saturate(.92); transition: transform .25s var(--ease-out), filter .25s ease; }
.thumb:hover img { transform: translateY(-2px); filter: saturate(1.05); }
.thumb figcaption { padding-top: 0.25rem; }
.thumb span { display: block; font-size: 0.58rem; line-height: 1.2; color: var(--ink-body); }
.thumb em { display: block; margin-top: 0.05rem; font-family: var(--ff-mono); font-style: normal; font-size: 0.46rem; letter-spacing: 0.04em; text-transform: uppercase; color: var(--ink-mute); }

@media (max-width: 760px) {
  .chartscroll { overflow: visible; }
  .chartbody { grid-template-columns: 2.1rem minmax(0, 1fr); gap: 0.3rem; min-width: 0; padding-bottom: 3.6rem; }
  .grouphead { font-size: 11px; gap: 0.2rem; letter-spacing: -0.01em; }
  .grouphead b { margin-left: 0.15rem; }
  .groups { gap: 0.5rem; }
  .bars { gap: 1px; }
  .barlabel { font-size: 9.2px; }
  .barval { font-size: 0.48rem; }
  .scenestrip__grid { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.5rem; }
  .thumb span { font-size: 0.6rem; }
}
@media (prefers-reduced-motion: reduce) {
  .bar { transform: none; transition: none; }
  .barval { opacity: 1; transition: none; }
}
</style>
