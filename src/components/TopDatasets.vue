<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from '@/composables/useI18n'
import PanelHead from './PanelHead.vue'
import snapshotJson from '@/data/downloads.json'

interface TopRepo {
  repo: string
  source: string
  downloads: number
  url: string
}

const snapshot = snapshotJson as unknown as { top: TopRepo[] }
const { t } = useI18n()

const compact = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)}K` : `${n}`

const items = computed(() => snapshot.top.slice(0, 10))
const max = computed(() => Math.max(...items.value.map((d) => d.downloads)))
const name = (repo: string) => repo.replace(/^RoboCOIN\//, '').replace(/_/g, ' ')
</script>

<template>
  <section class="topds">
    <PanelHead :label="t({ en: 'Top datasets', zh: '数据集 Top 10' })" :note="t({ en: 'cumulative', zh: '累计' })" />

    <ol class="topds__list">
      <li v-for="d in items" :key="d.repo" class="topds__row">
        <a class="topds__link" :href="d.url" target="_blank" rel="noopener noreferrer" :title="d.repo">
          <span class="topds__name">{{ name(d.repo) }}</span>
          <span class="topds__value">{{ compact(d.downloads) }}</span>
          <span class="topds__track"><i :style="{ width: `${(d.downloads / max) * 100}%` }" /></span>
        </a>
      </li>
    </ol>
  </section>
</template>

<style scoped>
.topds {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-width: 0;
}

.topds__list {
  display: flex;
  flex: 1;
  flex-direction: column;
  margin: 0.2rem 0 0;
  padding: 0;
  list-style: none;
}

.topds__row {
  display: flex;
  flex: 1;
  min-height: 0;
}

.topds__link {
  flex: 1;
  align-content: center;
}

.topds__row + .topds__row {
  border-top: 1px solid var(--line);
}

.topds__link {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: baseline;
  column-gap: 0.5rem;
  padding: 0.14rem 0 0.16rem;
  text-decoration: none;
  color: inherit;
}

.topds__link:hover {
  text-decoration: none;
}

.topds__name {
  overflow: hidden;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  line-height: 1.15;
  letter-spacing: 0.01em;
  color: var(--ink-soft);
  white-space: nowrap;
  text-overflow: ellipsis;
}

.topds__link:hover .topds__name {
  color: var(--ink);
}

.topds__value {
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  line-height: 1.15;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

.topds__track {
  grid-column: 1 / -1;
  display: block;
  height: 2.5px;
  margin-top: 0.16rem;
  background: var(--line);
}

.topds__track i {
  display: block;
  height: 100%;
  background: var(--c-blue);
  opacity: 0.85;
}
</style>
