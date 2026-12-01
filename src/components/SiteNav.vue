<script setup lang="ts">
import { computed } from 'vue'
import { COVER, SITE } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { useScrollSpy } from '@/composables/useScrollSpy'
import { useHeroVisible } from '@/composables/useHeroVisible'
import { useTheme } from '@/composables/useTheme'

const { t, toggle } = useI18n()
const { resolved, toggle: toggleTheme } = useTheme()
const { progress } = useScrollSpy([])
const heroVisible = useHeroVisible()

const themeLabel = computed(() =>
  t({
    en: `Switch to ${resolved.value === 'dark' ? 'light' : 'dark'} theme`,
    zh: `切换到${resolved.value === 'dark' ? '浅色' : '深色'}主题`,
  }),
)

const BAAI_MARK = 'logos/baai-mark.png'
const WORDMARK = 'logos/robocoin-dark.png'

const ACTIONS = [
  { id: 'download', href: 'https://flagopen.github.io/RoboCOIN-DataManager/', primary: true, label: { en: 'Download', zh: '下载' } },
  { id: 'report', href: 'https://arxiv.org/abs/2511.17441', primary: false, label: { en: 'Report', zh: '报告' } },
  { id: 'github', href: 'https://github.com/FlagOpen/RoboCOIN', primary: false, label: { en: 'GitHub', zh: 'GitHub' } },
] as const
</script>

<template>
  <header class="nav" :data-cover="heroVisible ? 'true' : 'false'">
    <div class="nav__inner">
      <a class="nav__brand" href="#top" :aria-label="`${SITE.name} — ${t(COVER.eyebrow)}`">
        <img class="nav__logo" :src="BAAI_MARK" alt="BAAI" />
        <span class="nav__rule" aria-hidden="true" />
        <img class="nav__wordmark" :src="WORDMARK" alt="RoboCOIN" />
      </a>

      <nav class="nav__actions" :aria-label="t({ en: 'Dataset resources', zh: '数据集资源' })">
        <a
          v-for="action in ACTIONS"
          :key="action.id"
          class="nav__act"
          :class="{ 'nav__act--primary': action.primary }"
          :href="action.href"
          target="_blank"
          rel="noopener noreferrer"
          :aria-label="t(action.label)"
        >
          <svg v-if="action.id === 'download'" class="nav__ico" viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
            <ellipse cx="8" cy="3.5" rx="5.5" ry="2.2" />
            <path d="M2.5 3.5v4c0 1.2 2.5 2.2 5.5 2.2s5.5-1 5.5-2.2v-4" />
            <path d="M8 10v4.2M5.5 11.8 8 14l2.5-2.2" />
          </svg>
          <svg v-else-if="action.id === 'report'" class="nav__ico" viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
            <path d="M4 1.8h5.2L13 5.4v8.8H4z" />
            <path d="M9 1.8v3.8h4M6 8.5h4.5M6 11h4.5" />
          </svg>
          <svg v-else class="nav__ico nav__ico--mark" viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">
            <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
          </svg>
          <span class="nav__act-label">{{ t(action.label) }}</span>
        </a>

        <button class="nav__theme" type="button" :aria-label="themeLabel" :title="themeLabel" @click="toggleTheme">
          <svg v-if="resolved === 'dark'" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            <circle cx="8" cy="8" r="3.1" />
            <path d="M8 1.4v1.7M8 12.9v1.7M1.4 8h1.7M12.9 8h1.7M3.3 3.3l1.2 1.2M11.5 11.5l1.2 1.2M3.3 12.7l1.2-1.2M11.5 4.5l1.2-1.2" />
          </svg>
          <svg v-else viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            <path d="M13.2 9.8A5.6 5.6 0 0 1 6.2 2.8a5.6 5.6 0 1 0 7 7z" />
          </svg>
        </button>

        <button class="nav__lang" type="button" :aria-label="t({ en: 'Switch language', zh: '切换语言' })" @click="toggle">
          {{ t({ en: '中文', zh: 'EN' }) }}
        </button>
      </nav>
    </div>
    <div class="nav__progress" :style="{ transform: `scaleX(${progress})` }" aria-hidden="true" />
  </header>
</template>

<style scoped>
.nav { position: fixed; inset: 0 0 auto 0; z-index: 60; background: var(--nav-bg); backdrop-filter: saturate(160%) blur(12px); transition: background-color var(--dur-3) var(--ease), backdrop-filter var(--dur-3) var(--ease); }
.nav[data-cover='true'] { background: var(--cover-top); backdrop-filter: none; }
.nav__inner {
  height: var(--nav-h);
  display: flex; align-items: center; justify-content: space-between; gap: 1.25rem;
  width: min(100% - var(--page-gutter) * 2, calc(var(--article-w) + var(--toc-w) + var(--toc-gap)));
  margin-left: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap)));
}
.nav__brand { display: flex; align-items: center; gap: 0.72rem; flex: none; }
.nav__rule { width: 1px; height: 20px; background: var(--line-strong); flex: none; }
.nav__brand:hover { text-decoration: none; }
.nav__logo { height: 22px; width: auto; display: block; }
.nav__wordmark { height: 24px; width: auto; display: block; position: relative; top: -2px; }
.nav__actions { display: flex; align-items: center; gap: 0.9rem; flex: none; }
.nav__act {
  display: inline-flex; align-items: center; padding: 0.3rem 0;
  color: var(--ink-soft); font-size: var(--fs-small); font-weight: 550; line-height: 1.2;
  text-decoration: none; transition: color var(--dur) var(--ease);
}
.nav__act:hover { color: var(--ink); text-decoration: none; }
.nav__act--primary { color: var(--c-accent); }
.nav__ico { flex: none; margin-right: 0.3rem; margin-bottom: -0.06em; fill: none; stroke: currentColor; stroke-width: 1.4; stroke-linecap: round; stroke-linejoin: round; }
.nav__ico--mark { fill: currentColor; stroke: none; }
.nav__lang { margin-left: 0.2rem; border: 0; background: none; padding: 0.2rem 0; font: inherit; font-size: var(--fs-micro); font-weight: 550; letter-spacing: 0.02em; color: var(--ink-mute); cursor: pointer; transition: color var(--dur) var(--ease); }
.nav__lang:hover { color: var(--ink); }
.nav__theme { display: grid; place-items: center; width: 26px; height: 26px; margin-left: 0.1rem; padding: 0; border: 0; border-radius: 50%; background: none; color: var(--ink-mute); cursor: pointer; transition: color var(--dur) var(--ease), background var(--dur) var(--ease); }
.nav__theme:hover { color: var(--ink); background: color-mix(in srgb, var(--ink) 7%, transparent); }
.nav__theme svg { fill: none; stroke: currentColor; stroke-width: 1.2; stroke-linecap: round; stroke-linejoin: round; }
.nav__progress { height: 1px; background: var(--c-accent); transform-origin: 0 50%; opacity: 0.65; transition: transform 90ms linear; }

@media (max-width: 1180px) { .nav__link-wrap { display: none; } }
@media (max-width: 640px) {
  .nav__brand { gap: 0.65rem; }
  .nav__rule { display: none; }
  .nav__logo { height: 18px; }
  .nav__wordmark { height: 19px; top: -1px; }
}
@media (max-width: 560px) {
  .nav__act { font-size: var(--fs-micro); }
}
@media (max-width: 820px) {
  .nav__actions { gap: 0.55rem; }
  .nav__act-label { display: none; }
  .nav__ico { margin-right: 0; }
  .nav__act--primary .nav__act-label { display: inline; }
  .nav__act--primary .nav__ico { margin-right: 0.3rem; }
}
@media (max-width: 500px) {
  .nav__act--primary .nav__act-label { display: none; }
  .nav__act--primary .nav__ico { margin-right: 0; }
}
@media (max-width: 480px) {
  .nav__logo, .nav__rule { display: none; }
  .nav__wordmark { height: 20px; top: 0; }
  .nav__actions { gap: 0.45rem; }
  .nav__inner { width: calc(100% - 1.6rem); }
}
@media (max-width: 1359px) {
  .nav__inner { width: min(100% - 2.5rem, var(--article-w)); margin-inline: auto; }
}
</style>
