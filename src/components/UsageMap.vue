<script setup lang="ts">
import { computed, ref } from 'vue'
import { useI18n } from '@/composables/useI18n'
import PanelHead from './PanelHead.vue'
import countriesJson from '@/data/usage-countries.json'
import { COUNTRY_NAMES, MAP_LAND, MAP_POINTS, type UsageRegion } from '@/data/usage-map'

interface CountryRow { code: string; name: string; mentions: number; units: number }
const snapshot = countriesJson as unknown as { papersWithAffiliations: number; items: CountryRow[] }

const { t } = useI18n()

const total = computed(() => snapshot.items.reduce((n, item) => n + item.mentions, 0))
const unknown = computed(() => snapshot.items.find((item) => item.code === 'ZZ')?.mentions ?? 0)
const known = computed(() => total.value - unknown.value)

/** Only codes with an anchor on the dotted map can be drawn; the rest still count. */
const regions = computed<UsageRegion[]>(() =>
  snapshot.items
    .filter((item) => item.mentions > 0 && MAP_POINTS[item.code])
    .map((item) => ({
      code: item.code,
      name: COUNTRY_NAMES[item.code] ?? { en: item.code, zh: item.name },
      appearances: item.mentions,
      shareAll: (item.mentions / total.value) * 100,
      units: item.units,
    })),
)

const max = computed(() => Math.max(...regions.value.map((r) => r.appearances), 1))
const level = (n: number) => (max.value > 1 ? Math.log(n) / Math.log(max.value) : 1)
const fill = (n: number) => `color-mix(in srgb, var(--c-blue) ${Math.round(28 + 72 * level(n))}%, var(--t-blue))`
const radius = (n: number) => (3.8 + 8.2 * level(n)).toFixed(2)

// Big marks first, small ones on top, so a one-mention country is not lost
// under its larger neighbour.
const markers = computed(() => [...regions.value].sort((a, b) => b.appearances - a.appearances))
const ticks = computed(() => [...new Set([1, 10, 100, max.value].filter((n) => n <= max.value))])
const tickAt = (n: number) => `${(level(n) * 100).toFixed(1)}%`

const hovered = ref<string | null>(null)
const active = computed(() => regions.value.find((r) => r.code === hovered.value) ?? null)
const coords = (r: UsageRegion) => MAP_POINTS[r.code] ?? [0, 0]
const unitLabel = t({ en: 'units', zh: '家单位' })
const appearanceLabel = t({ en: 'appearances', zh: '次出现' })
const headNote = computed(() => t({ en: `${total.value} appearances`, zh: `${total.value} 次出现` }))
const idleHint = computed(() =>
  t({ en: `${known.value} geolocated · ${unknown.value} unknown · hover a country`, zh: `${known.value} 次可定位 · ${unknown.value} 次未知 · 悬停查看` }),
)
</script>

<template>
  <section class="map">
    <PanelHead
      :label="t({ en: 'Usage map', zh: '使用地图' })"
      :note="headNote"
    />

    <svg
      class="map__svg"
      viewBox="0 0 720 300"
      role="img"
      :aria-label="`Affiliation appearances by country: ${regions.map((r) => `${r.name.en} ${r.appearances}`).join(', ')}`"
      @pointerleave="hovered = null"
    >
      <g class="map__land">
        <circle v-for="(p, i) in MAP_LAND" :key="i" :cx="p[0]" :cy="p[1]" r="1.35" />
      </g>
      <g
        v-for="r in markers"
        :key="r.code"
        class="map__marker"
        :class="{ 'is-on': hovered === r.code }"
        @pointerenter="hovered = r.code"
      >
        <title>{{ t(r.name) }} · {{ r.appearances }}</title>
        <circle class="map__hit" :cx="coords(r)[0]" :cy="coords(r)[1]" r="13" />
        <circle
          class="map__dot"
          :cx="coords(r)[0]"
          :cy="coords(r)[1]"
          :r="radius(r.appearances)"
          :style="{ fill: fill(r.appearances) }"
        />
      </g>
    </svg>

    <div class="map__legend">
      <span class="map__legend-label">{{ t({ en: 'appearances · log', zh: '单位出现次数 · 对数' }) }}</span>
      <div class="map__scale">
        <i class="map__bar" />
        <span
          v-for="tick in ticks"
          :key="tick"
          class="map__tick"
          :class="{ 'is-first': tick === ticks[0], 'is-last': tick === ticks[ticks.length - 1] }"
          :style="{ left: tickAt(tick) }"
        >{{ tick }}</span>
      </div>
    </div>

    <p class="map__readout">
      <template v-if="active">
        <b>{{ t(active.name) }}</b>
        · {{ active.appearances }} {{ appearanceLabel }}
        · {{ active.units }} {{ unitLabel }}
        · {{ active.shareAll.toFixed(1) }}%
      </template>
      <template v-else>
        {{ idleHint }}
      </template>
    </p>
  </section>
</template>

<style scoped>
.map {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-width: 0;
}

.map__svg {
  display: block;
  width: 100%;
  height: auto;
  margin-top: 0.35rem;
  overflow: visible;
}

.map__land {
  fill: var(--ink-mute);
  opacity: 0.18;
}

.map__hit {
  fill: transparent;
}

.map__dot {
  stroke: var(--paper);
  stroke-width: 0.8;
  transition: stroke-width 0.15s ease;
}

.map__marker {
  cursor: pointer;
}

.map__marker.is-on .map__dot {
  stroke-width: 1.6;
}

.map__legend {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  margin-top: 0.35rem;
}

.map__legend-label {
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.04em;
  color: var(--ink-mute);
  white-space: nowrap;
}

.map__scale {
  position: relative;
  flex: 1;
  height: 16px;
  min-width: 0;
}

.map__bar {
  position: absolute;
  inset: 3px 0 auto;
  height: 5px;
  border-radius: 0;
  background: linear-gradient(90deg, color-mix(in srgb, var(--c-blue) 28%, var(--t-blue)), var(--c-blue));
}

.map__tick {
  position: absolute;
  top: 11px;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  line-height: 1;
  color: var(--ink-mute);
  transform: translateX(-50%);
  white-space: nowrap;
}

.map__tick.is-first {
  transform: none;
}

.map__tick.is-last {
  transform: translateX(-100%);
}

.map__readout {
  margin: auto 0 0;
  padding-top: 0.5rem;
  min-height: 1.2em;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  line-height: 1.45;
  letter-spacing: 0.01em;
  color: var(--ink-mute);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.map__readout b {
  font-weight: 500;
  color: var(--ink);
}
</style>
