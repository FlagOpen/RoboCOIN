<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { COVER, SITE, UI } from '@/content'
import { GROUP, groupReleases } from '@/data/group'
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

/**
 * The family menu, centred in the bar: the group hub and the two releases.
 * A disclosure rather than an ARIA menu — the panel is a short list of links,
 * so Tab is the right way through it and nothing needs custom key handling.
 */
const groupRows = groupReleases('robocoin')
const groupOpen = ref(false)
const groupWrap = ref<HTMLElement | null>(null)

function openGroup() {
  groupOpen.value = true
}

/**
 * Hover keeps the menu open; it closes on leave unless the keyboard is already
 * inside the panel. Focus on the trigger alone does not hold it open — a click
 * leaves the button focused, and the menu should still go when the pointer does.
 */
function onGroupMouseLeave() {
  const panel = groupWrap.value?.querySelector('.nav__group-menu')
  if (panel?.contains(document.activeElement)) return
  closeGroup()
}

function closeGroup(returnFocus = false) {
  if (!groupOpen.value) return
  groupOpen.value = false
  if (returnFocus) {
    groupWrap.value?.querySelector<HTMLButtonElement>('.nav__group-trigger')?.focus()
  }
}

function onGroupFocusOut(event: FocusEvent) {
  const wrap = groupWrap.value
  if (!wrap || !wrap.contains(event.relatedTarget as Node | null)) closeGroup()
}

function onGroupPointer(event: PointerEvent) {
  if (!groupOpen.value) return
  const wrap = groupWrap.value
  if (!wrap || !wrap.contains(event.target as Node)) closeGroup()
}

onMounted(() => document.addEventListener('pointerdown', onGroupPointer))
onBeforeUnmount(() => document.removeEventListener('pointerdown', onGroupPointer))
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
    <!-- The family: centred on the bar at wide widths, its own row on phones. -->
    <div
      ref="groupWrap"
      class="nav__group"
      :class="{ 'is-open': groupOpen }"
      @mouseenter="openGroup"
      @mouseleave="onGroupMouseLeave"
      @focusout="onGroupFocusOut"
      @keydown.esc="closeGroup(true)"
    >
      <button
        class="nav__group-trigger"
        type="button"
        aria-haspopup="true"
        aria-controls="group-menu"
        :aria-expanded="groupOpen"
        @click="openGroup"
      >
        <!-- three stacked planes: this release plus its siblings and the page
             above them, which is what the panel lists -->
        <svg class="nav__group-icon" viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
          <path d="M8 2.1 13.2 4.2 8 6.3 2.8 4.2 8 2.1Z" />
          <path d="M2.8 8.1 8 10.2 13.2 8.1" />
          <path d="M2.8 11.6 8 13.7 13.2 11.6" />
        </svg>
        {{ t(UI.moreResearch) }}
        <svg class="nav__group-chev" viewBox="0 0 10 6" width="9" height="6" aria-hidden="true">
          <path d="M1 1l4 4 4-4" />
        </svg>
      </button>

      <nav id="group-menu" class="nav__group-menu" :aria-label="t(UI.groupMenu)">
        <a
          class="nav__group-item nav__group-item--home"
          :href="GROUP.home"
          target="_blank"
          rel="noopener noreferrer"
          @click="closeGroup()"
        >
          <span class="nav__group-year">{{ t(UI.groupTag) }}</span>
          <span class="nav__group-name">{{ t(UI.groupName) }}</span>
          <span class="nav__group-arrow" aria-hidden="true">↗</span>
        </a>

        <div class="nav__group-rule" aria-hidden="true" />

        <a
          v-for="row in groupRows"
          :key="row.id"
          class="nav__group-item"
          :href="row.href"
          :target="row.current ? undefined : '_blank'"
          :rel="row.current ? undefined : 'noopener noreferrer'"
          :aria-current="row.current ? 'page' : undefined"
          @click="closeGroup()"
        >
          <span class="nav__group-year">{{ row.year }}</span>
          <span class="nav__group-name">{{ row.name }}</span>
          <span v-if="row.current" class="nav__group-dot" aria-hidden="true" />
          <span v-else class="nav__group-arrow" aria-hidden="true">↗</span>
        </a>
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
  /* The bar runs from the contents rail to the notes rail, so the resource
     links end where the margin notes end rather than where the article does. */
  width: min(calc(100% - 2.5rem), calc(var(--article-w) + (var(--toc-w) + var(--toc-gap)) * 2));
  margin-inline: auto;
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

/* ---- the family menu ----
   One control, centred on the bar, names the work around the release: the
   group hub and the two corpora. Set as type like the rest of the masthead,
   not as a chip; the panel borrows the paper, rule and shadow of the page. */
.nav__group { position: absolute; left: 50%; top: calc(var(--nav-h) / 2); transform: translate(-50%, -50%); z-index: 2; }
.nav__group-trigger {
  display: inline-flex; align-items: center; gap: 0.42rem;
  padding: 0.2rem 0; border: 0; background: none;
  font: inherit; font-size: var(--fs-small); font-weight: 550; line-height: 1.2;
  color: var(--ink-soft); cursor: pointer; transition: color var(--dur) var(--ease);
}
.nav__group-trigger:hover, .nav__group.is-open .nav__group-trigger { color: var(--ink); }
.nav__group-trigger:focus-visible { outline: var(--focus); outline-offset: 3px; border-radius: 2px; }
.nav__group-icon { flex: none; fill: none; stroke: currentColor; stroke-width: 1.4; stroke-linecap: round; stroke-linejoin: round; opacity: 0.85; }
.nav__group-chev {
  flex: none; fill: none; stroke: currentColor; stroke-width: 1.4;
  stroke-linecap: round; stroke-linejoin: round; opacity: 0.55;
  transition: transform var(--dur-1) var(--ease), opacity var(--dur-1) var(--ease);
}
.nav__group.is-open .nav__group-chev { transform: rotate(180deg); opacity: 1; }
.nav__group-menu {
  position: absolute; top: calc(100% + 0.7rem); left: 50%; width: 264px;
  max-width: calc(100vw - 2rem); padding: 0.35rem;
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md);
  box-shadow: var(--e-2); opacity: 0; visibility: hidden; pointer-events: none;
  transform: translate(-50%, -4px);
  transition: opacity var(--dur-1) var(--ease), transform var(--dur-1) var(--ease), visibility var(--dur-1) var(--ease);
}
.nav__group.is-open .nav__group-menu { opacity: 1; visibility: visible; pointer-events: auto; transform: translate(-50%, 0); }
/* An invisible strip across the 0.7rem gap, so the pointer can travel from
   the trigger down to the panel without leaving the wrapper and closing it. */
.nav__group-menu::before { content: ''; position: absolute; top: -0.75rem; left: 0; right: 0; height: 0.75rem; }
.nav__group-item {
  display: flex; align-items: baseline; gap: 0.55rem; padding: 0.5rem 0.6rem;
  border-radius: var(--r-sm); text-decoration: none; transition: background var(--dur-1) var(--ease);
}
.nav__group-item:hover, .nav__group-item:focus-visible { background: var(--surface-2); text-decoration: none; }
.nav__group-item:focus-visible { outline: var(--focus); outline-offset: -2px; }
.nav__group-item--home { padding-block: 0.55rem; }
.nav__group-name { color: var(--ink); font-size: var(--fs-small); font-weight: 600; line-height: 1.3; }
.nav__group-year {
  flex: none; width: 2.2rem; font-family: var(--ff-mono); font-size: var(--fs-tick);
  letter-spacing: 0.08em; color: var(--ink-mute);
}
.nav__group-arrow { margin-left: auto; align-self: center; color: var(--ink-mute); font-size: 0.82em; }
.nav__group-dot { flex: none; align-self: center; width: 5px; height: 5px; margin-left: auto; border-radius: 50%; background: var(--c-accent); }
.nav__group-rule { height: 1px; margin: 0.3rem 0.55rem; background: var(--line); }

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
/* A phone cannot hold the brand, the centred menu and the resource links on
   one line: the family menu takes a second, centred row, and the document is
   inset by that row through --nav-row2. */
@media (max-width: 860px) {
  .nav__group {
    position: static; transform: none;
    display: flex; align-items: center; justify-content: center;
    height: var(--nav-row2); border-top: 1px solid var(--line);
  }
}
@media (max-width: 1359px) {
  .nav__inner { width: min(100% - 2.5rem, var(--article-w)); margin-inline: auto; }
}
</style>
