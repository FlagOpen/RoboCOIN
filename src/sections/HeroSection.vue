<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { COVER, SITE } from '@/content'
import { useI18n } from '@/composables/useI18n'
const { t } = useI18n()

const FILM = { src: 'media/hero/overview.mp4', poster: 'media/hero/poster.webp' }
const WORDMARK = 'logos/robocoin-dark.png'

const videoEl = ref<HTMLVideoElement | null>(null)
const stageEl = ref<HTMLDivElement | null>(null)
const isFull = ref(false)
const userPaused = ref(false)
const playing = ref(false)
const muted = ref(true)
const volume = ref(0.8)
const current = ref(0)
const duration = ref(0)

const clock = (s: number) =>
  Number.isFinite(s) && s > 0
    ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
    : '0:00'

const progress = computed(() => (duration.value ? current.value / duration.value : 0))

function togglePlay() {
  const el = videoEl.value
  if (!el) return
  if (el.paused) { userPaused.value = false; void el.play().catch(() => {}) }
  else { userPaused.value = true; el.pause() }
}
function setMuted(next: boolean) {
  const el = videoEl.value
  if (!el) return
  el.muted = next
  muted.value = next
  if (!next && el.volume === 0) setVolume(0.8)
}
function setVolume(next: number) {
  const el = videoEl.value
  if (!el) return
  const v = Math.min(1, Math.max(0, next))
  el.volume = v
  volume.value = v
  if (v === 0 && !el.muted) { el.muted = true; muted.value = true }
  if (v > 0 && el.muted) { el.muted = false; muted.value = false }
}
function seek(e: Event) {
  const el = videoEl.value
  if (!el) return
  const next = Number((e.target as HTMLInputElement).value)
  if (Number.isFinite(next)) el.currentTime = next
}
const onFullChange = () => { isFull.value = !!document.fullscreenElement }
function toggleFull() {
  const el = stageEl.value
  if (!el) return
  if (document.fullscreenElement) void document.exitFullscreen().catch(() => {})
  else void el.requestFullscreen?.().catch(() => {})
}

let visibility: IntersectionObserver | null = null
onMounted(() => {
  const el = videoEl.value
  document.addEventListener('fullscreenchange', onFullChange)
  if (!el) return
  el.volume = volume.value
  playing.value = !el.paused
  visibility = new IntersectionObserver(([entry]) => {
    const v = videoEl.value
    if (!v) return
    if (entry.isIntersecting) { if (!userPaused.value) void v.play().catch(() => {}) }
    else if (!v.paused) v.pause()
  }, { threshold: 0.08 })
  visibility.observe(el)
})
onBeforeUnmount(() => {
  document.removeEventListener('fullscreenchange', onFullChange)
  visibility?.disconnect()
  visibility = null
  videoEl.value?.pause()
})

const ACTIONS = COVER.actions
</script>

<template>
  <section id="top" class="cover">
    <img class="cover__mark" :src="WORDMARK" alt="" aria-hidden="true" />

    <div class="cover__inner">
      <h1 class="cover__title">{{ t(COVER.title) }}</h1>
      <p class="cover__tldr">{{ t(COVER.tldr) }}</p>
      <p class="cover__byline">
        <span>{{ SITE.team }}</span>
        <span class="cover__sep" aria-hidden="true">·</span>
        <span>{{ t(SITE.date) }}</span>
      </p>

      <figure ref="stageEl" class="film">
        <div class="film__stage">
          <div class="film__glow">
            <video
              ref="videoEl"
              class="film__video"
              :src="FILM.src"
              :poster="FILM.poster"
              autoplay
              muted
              playsinline
              preload="metadata"
              @play="playing = true"
              @pause="playing = false"
              @timeupdate="current = videoEl?.currentTime ?? 0"
              @loadedmetadata="duration = videoEl?.duration ?? 0"
              @volumechange="muted = videoEl?.muted ?? true; volume = videoEl?.volume ?? 0"
            />
          </div>

        </div>
          <div class="film__bar">
            <button class="film__btn" type="button" :aria-label="playing ? t({ en: 'Pause film', zh: '暂停影片' }) : t({ en: 'Play film', zh: '播放影片' })" @click="togglePlay">
              <svg v-if="playing" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect x="3.4" y="2.6" width="3" height="10.8" rx="0.8" /><rect x="9.6" y="2.6" width="3" height="10.8" rx="0.8" /></svg>
              <svg v-else viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M4.2 2.6 13 8l-8.8 5.4z" /></svg>
            </button>
            <span class="film__time">{{ clock(current) }}</span>
            <span class="film__sep" aria-hidden="true">/</span>
            <span class="film__time">{{ clock(duration) }}</span>
            <input class="film__seek" type="range" min="0" :max="duration || 0" step="0.1" :value="current" :style="{ '--p': progress }" :aria-label="t({ en: 'Seek film', zh: '调整影片进度' })" @input="seek" />
            <button class="film__btn film__btn--sm" type="button" :aria-label="muted ? t({ en: 'Unmute', zh: '取消静音' }) : t({ en: 'Mute', zh: '静音' })" @click="setMuted(!muted)">
              <svg v-if="muted" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M2.5 6h2.2L8 3.4v9.2L4.7 10H2.5z" /><path d="m11 6.2 3 3.6M14 6.2l-3 3.6" /></svg>
              <svg v-else viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M2.5 6h2.2L8 3.4v9.2L4.7 10H2.5z" /><path d="M10.6 5.4a3.6 3.6 0 0 1 0 5.2M12.4 3.6a6 6 0 0 1 0 8.8" /></svg>
            </button>
            <input class="film__vol" type="range" min="0" max="1" step="0.01" :value="volume" :style="{ '--p': volume }" :aria-label="t({ en: 'Volume', zh: '音量' })" @input="setVolume(Number(($event.target as HTMLInputElement).value))" />
            <button class="film__btn film__btn--sm" type="button" :aria-label="t({ en: 'Fullscreen', zh: '全屏' })" @click="toggleFull">
              <svg v-if="isFull" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 2v4H2M10 2v4h4M6 14v-4H2M10 14v-4h4" /></svg>
              <svg v-else viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4" /></svg>
            </button>
          </div>
      </figure>

    </div>

    <div class="cover__facts">
      <div class="cover__facts-inner">
      <div class="strip">
        <div v-for="(m, i) in COVER.metrics" :key="i" class="strip__cell">
          <p class="strip__value">{{ m.value }}<span v-if="m.unit" class="strip__unit">{{ m.unit }}</span></p>
          <p class="strip__label">{{ t(m.label) }}</p>
          <p class="strip__sub">{{ t(m.sub) }}</p>
        </div>
      </div>

      <a class="cover__news" href="#usage">
        <span class="cover__news-tag">{{ t({ en: 'News', zh: '动态' }) }}</span>
        <span class="cover__news-body">{{ t({ en: 'RoboCOIN has passed 100M downloads; 80+ works across VLA, WAM, world models and benchmarks train on or evaluate it.', zh: 'RoboCOIN 下载量突破 1 亿次，已有 80 多项工作直接用它训练或评测，覆盖 VLA、WAM、世界模型与评测基准。' }) }}</span>
        <span class="cover__news-more" aria-hidden="true">{{ t({ en: 'See usage', zh: '查看使用情况' }) }}<i>↗</i></span>
      </a>

      <div class="cover__actions">
        <a v-for="action in ACTIONS" :key="action.id" class="cover__act" :class="{ 'cover__act--primary': action.primary }"
          :href="action.href" target="_blank" rel="noopener noreferrer">
          <svg v-if="action.icon === 'data'" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true" class="cover__ico">
            <ellipse cx="8" cy="3.5" rx="5.5" ry="2.2" /><path d="M2.5 3.5v4c0 1.2 2.5 2.2 5.5 2.2s5.5-1 5.5-2.2v-4" /><path d="M8 10v4.2M5.5 11.8 8 14l2.5-2.2" />
          </svg>
          <svg v-else-if="action.icon === 'report'" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true" class="cover__ico">
            <path d="M4 1.8h5.2L13 5.4v8.8H4z" /><path d="M9 1.8v3.8h4M6 8.5h4.5M6 11h4.5" />
          </svg>
          <svg v-else viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" class="cover__ico cover__ico--mark">
            <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
          </svg>
          {{ t(action.label) }}
        </a>
      </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }

.cover {
  --c-cover: #2e5f9c;
  --ink: #111820;
  --ink-body: #28343e;
  --ink-soft: #475766;
  --ink-mute: #71808c;
  --line: #d7e2ec;
  --line-strong: #bccddd;
  --paper: #ffffff;
  --surface-2: #f2f6fa;
  position: relative;
  overflow: hidden;
  background:
    radial-gradient(62% 52% at 78% 0%, rgba(255, 255, 255, 0.72) 0%, rgba(255, 255, 255, 0) 62%),
    linear-gradient(180deg, #dcecff 0%, #e8f4ff 34%, #f4faff 56%, #ffffff 76%, #ffffff 100%);
  padding-top: clamp(1.1rem, 0.7rem + 1.2vw, 2rem);
  padding-bottom: 0;
}
.cover__mark {
  position: absolute; right: -6vw; top: -4rem; width: min(58vw, 860px); height: auto;
  opacity: 0.075; filter: blur(8px); pointer-events: none; user-select: none;
}
.cover__inner {
  position: relative;
  width: min(100% - var(--page-gutter) * 2, 1120px);
  margin-inline: auto;
}
.cover__title { max-width: none; font-size: var(--fs-h1); line-height: 1.08; letter-spacing: -0.031em; text-wrap: balance; }
.cover__tldr { max-width: none; margin: 0.85rem 0 0.45rem; font-size: var(--fs-lead); line-height: 1.55; color: var(--ink-body); }
.cover__byline { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.35rem; font-size: var(--fs-micro); color: var(--ink-mute); margin: 0 0 clamp(1.2rem, 1rem + 0.8vw, 1.8rem); }
.cover__sep { color: var(--line-strong); }

.film {
  margin: 0 0 clamp(1.4rem, 1rem + 1.4vw, 2.2rem);
  padding: 0;
  background: transparent;
  border-radius: 0;
  box-shadow: none;
}
.film__stage { position: relative; border-radius: 14px; overflow: hidden; background: var(--night); box-shadow: 0 30px 70px -38px rgba(35, 74, 119, 0.38); }
.film__glow { position: relative; }
.film__video { position: relative; width: 100%; aspect-ratio: 16 / 9; object-fit: cover; background: #0e1822; }
.film__bar { display: flex; align-items: center; gap: 0.55rem; padding: 0.55rem 0.15rem 0; background: transparent; border-top: 0; }
.film__btn { display: grid; place-items: center; width: 26px; height: 26px; padding: 0; border: 0; border-radius: 50%; background: transparent; color: var(--ink-soft); cursor: pointer; transition: background var(--dur) var(--ease), color var(--dur) var(--ease); }
.film__btn:hover { background: var(--surface-2); color: var(--ink); }
.film__btn svg { fill: currentColor; }
.film__btn--sm { width: 24px; height: 24px; }
.film__time { font-family: var(--ff-mono); font-size: var(--fs-tick); color: var(--ink-soft); font-variant-numeric: tabular-nums; }
.film__sep { color: var(--line-strong); font-size: var(--fs-tick); }
.film__seek { flex: 1; min-width: 60px; height: 16px; margin: 0 0.2rem; appearance: none; background: transparent; cursor: pointer; }
.film__seek::-webkit-slider-runnable-track { height: 2px; border-radius: 2px; background: linear-gradient(to right, var(--c-cover) calc(var(--p,0)*100%), var(--line) calc(var(--p,0)*100%)); }
.film__seek::-moz-range-track { height: 2px; border-radius: 2px; background: var(--line); }
.film__seek::-moz-range-progress { height: 2px; background: var(--c-cover); }
.film__seek::-webkit-slider-thumb { appearance: none; width: 9px; height: 9px; margin-top: -3.5px; border-radius: 50%; background: var(--c-cover); border: 0; }
.film__seek::-moz-range-thumb { width: 9px; height: 9px; border-radius: 50%; background: var(--c-cover); border: 0; }
.film__vol { width: 62px; height: 16px; appearance: none; background: transparent; cursor: pointer; }
.film__vol::-webkit-slider-runnable-track { height: 2px; background: linear-gradient(to right, var(--ink-mute) calc(var(--p,0)*100%), var(--line) calc(var(--p,0)*100%)); }
.film__vol::-moz-range-track { height: 2px; background: var(--line); }
.film__vol::-webkit-slider-thumb { appearance: none; width: 8px; height: 8px; margin-top: -3px; border-radius: 50%; background: var(--ink-mute); }

.cover__facts { position: relative; width: 100vw; margin-left: calc(50% - 50vw); background: transparent; border-top: 0; }
.cover__facts-inner { width: min(100% - var(--page-gutter) * 2, 1120px); margin-inline: auto; }
.strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: 0; border-top: 0; border-bottom: 0; }
.strip__cell { padding: clamp(1.15rem, 1rem + 0.6vw, 1.55rem) 1.15rem 1.25rem 0; }
.strip__cell + .strip__cell { border-left: 1px solid var(--line); padding-left: 1.15rem; }
.strip__value { font-family: var(--ff-display); font-size: clamp(2.15rem, 1.8rem + 1.5vw, 3.1rem); line-height: 1; letter-spacing: -0.03em; color: var(--ink); margin: 0 0 0.5rem; font-weight: 500; font-variant-numeric: tabular-nums; }
.strip__unit { font-size: 0.52em; color: var(--ink-soft); margin-left: 0.06em; }
.strip__label { margin: 0; font-size: var(--fs-small); color: var(--ink-body); }
.strip__sub { margin: 0.12rem 0 0; font-size: var(--fs-micro); color: var(--ink-mute); }

.cover__news { display: flex; align-items: center; flex-wrap: wrap; gap: 0.55rem 1rem; margin: 1.1rem 0 0; padding: 1rem 1.6rem; border: 2px solid var(--c-accent); border-radius: 999px; background: var(--paper); box-shadow: 0 18px 40px -30px rgba(20, 32, 43, 0.45); color: var(--ink); text-decoration: none; transition: box-shadow var(--dur-2) var(--ease), transform var(--dur-2) var(--ease); }
.cover__news:hover { box-shadow: 0 24px 48px -28px rgba(20, 32, 43, 0.5); text-decoration: none; transform: translateY(-1px); }
.cover__news-tag { flex: none; padding: 0.2rem 0.55rem 0.18rem; border-radius: 999px; background: var(--c-accent); color: var(--paper); font-family: var(--ff-mono); font-size: var(--fs-mark); font-weight: 500; letter-spacing: 0.12em; text-transform: uppercase; }
.cover__news-body { flex: 1; min-width: 0; font-size: var(--fs-body); font-weight: 500; line-height: 1.5; color: var(--ink); }
.cover__news-more { display: inline-flex; align-items: baseline; gap: 0.3rem; flex: none; font-family: var(--ff-mono); font-size: var(--fs-tick); letter-spacing: 0.02em; color: var(--c-accent); }
.cover__news-more i { font-style: normal; transition: transform var(--dur-1) var(--ease); }
.cover__news:hover .cover__news-more i { transform: translate(2px, -2px); }

:global(html[data-theme='dark'] .cover__news) { background: #101b25; }

@media (max-width: 720px) {
  .cover__news { border-radius: 18px; flex-wrap: wrap; gap: 0.5rem 0.6rem; padding: 0.9rem 1.05rem; }
  .cover__news-body { order: 2; flex-basis: 100%; font-size: var(--fs-small); }
  .cover__news-more { order: 3; margin-left: auto; }
}

.cover__actions { display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 0.65rem 1.9rem; padding: 1.3rem 0 1.5rem; }
.cover__act { display: inline-flex; align-items: center; gap: 0.4rem; color: var(--ink-body); font-size: var(--fs-small); font-weight: 550; text-decoration: none; transition: color var(--dur) var(--ease); }
.cover__act:hover { color: var(--ink); text-decoration: none; }
.cover__act--primary { color: var(--ink); font-weight: 650; }
.cover__ico { fill: none; stroke: currentColor; stroke-width: 1.35; stroke-linecap: round; stroke-linejoin: round; }
.cover__ico--mark { fill: currentColor; stroke: none; }

@media (max-width: 600px) {
  .cover__title { font-size: 1.9rem; letter-spacing: -0.028em; }
}
@media (max-width: 420px) {
  .cover__title { font-size: 1.72rem; }
}
@media (max-width: 760px) {
  .cover__inner, .cover__facts-inner { width: min(100% - 1.75rem, 1120px); }
  .strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .strip__cell:nth-child(3) { border-left: 0; border-top: 1px solid var(--line); padding-left: 0; }
  .strip__cell:nth-child(4) { border-top: 1px solid var(--line); }
  .film__vol { display: none; }
  .cover__mark { opacity: 0.045; width: 96vw; }
}
@media (max-width: 520px) {
  .cover__actions { gap: 0.55rem 1rem; }
  .cover__act { font-size: var(--fs-micro); }
  .film__time:nth-of-type(2), .film__sep { display: none; }
}
</style>
