<script setup lang="ts">
import { computed, ref } from 'vue'
import { NAV, UI } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { useScrollSpy } from '@/composables/useScrollSpy'
import { useHeroVisible } from '@/composables/useHeroVisible'

const { t } = useI18n()
const ids = NAV.flatMap((n) => [n.id, ...(n.children?.map((c) => c.id) ?? [])])
const { active } = useScrollSpy(ids)
const heroVisible = useHeroVisible()

const clicked = ref<string | null>(null)
let clearClick = 0
const current = computed(() => clicked.value ?? active.value)
const openSection = (item: (typeof NAV)[number]) =>
  current.value === item.id || item.children?.some((c) => c.id === current.value)

function go(e: MouseEvent, id: string) {
  e.preventDefault()
  const el = document.getElementById(id)
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  history.replaceState(null, '', `#${id}`)
  clicked.value = id
  window.clearTimeout(clearClick)
  clearClick = window.setTimeout(() => { clicked.value = null }, 1600)
}
</script>

<template>
  <aside class="toc" :data-hidden="heroVisible ? 'true' : 'false'" :aria-label="t(UI.contents)">
    <p class="toc__label">{{ t(UI.contents) }}</p>
    <nav class="toc__links">
      <template v-for="item in NAV" :key="item.id">
        <a class="toc__item" :class="{ 'is-open': openSection(item) }" :href="`#${item.id}`"
          :aria-current="current === item.id ? 'true' : undefined" @click="go($event, item.id)">
          <span v-if="item.num" class="toc__num">{{ item.num }}</span>{{ t(item.label) }}
        </a>
        <a v-for="child in item.children" :key="child.id" class="toc__sub" :href="`#${child.id}`"
          :aria-current="current === child.id ? 'true' : undefined" @click="go($event, child.id)">{{ t(child.label) }}</a>
      </template>
    </nav>
  </aside>
</template>

<style scoped>
.toc { position: fixed; left: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap))); top: calc(var(--nav-h) + 2.8rem); width: var(--toc-w); z-index: 40; transition: opacity var(--dur-3) var(--ease), transform var(--dur-3) var(--ease); }
.toc[data-hidden='true'] { opacity: 0; transform: translateY(-0.4rem); pointer-events: none; }
.toc__label { margin: 0 0 1rem; font-size: 0.72rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--ink-mute); }
.toc__links { display: grid; gap: 0.18rem; }
.toc__links a { display: flex; align-items: baseline; gap: 0.45em; padding: 0.42rem 0; color: var(--ink-soft); font-size: 0.93rem; line-height: 1.42; white-space: nowrap; text-decoration: none; transition: color var(--dur) var(--ease); }
.toc__links a:hover { color: var(--ink); text-decoration: none; }
.toc__links a[aria-current='true'] { color: var(--c-accent); font-weight: 560; }
.toc__item.is-open { color: var(--ink); }
.toc__item:not(:has(.toc__num)) { color: var(--ink-mute); }
.toc__item:not(:has(.toc__num))[aria-current='true'] { color: var(--c-accent); }
.toc__sub { margin-left: 0.15rem; padding: 0.3rem 0 0.3rem 1.1rem !important; border-left: 1px solid var(--line); font-size: 0.8rem !important; line-height: 1.4; color: var(--ink-mute) !important; }
.toc__sub:hover { color: var(--ink) !important; }
.toc__sub[aria-current='true'] { color: var(--c-accent) !important; font-weight: 560; border-left-color: var(--c-accent); }
.toc__num { font-family: var(--ff-mono); font-size: var(--fs-micro); color: var(--ink-mute); }
.toc__links a[aria-current='true'] .toc__num { color: var(--c-accent); }
@media (max-width: 1359px) { .toc { display: none; } }
</style>
