<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { FRAMES, PYRAMID } from '@/content'
import type { Bi } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'
import FigCaption from '@/components/FigCaption.vue'
import { useInView } from '@/composables/useReveal'

const { t } = useI18n()

const start = Math.max(0, FRAMES.findIndex((f) => f.index === PYRAMID.defaultIndex))
const i = ref(start)
const frame = computed(() => FRAMES[i.value])
const playing = ref(false)
const { el: viewerEl, shown } = useInView<HTMLElement>({ margin: '0px 0px -18% 0px', threshold: 0.2 })
let timer: number | null = null

const L: Record<string, Bi> = {
  stationary: { en: 'stationary', zh: '静止' },
  forward: { en: 'forward', zh: '向前' },
  down: { en: 'down', zh: '向下' },
  up: { en: 'up', zh: '向上' },
  right: { en: 'right', zh: '向右' },
  left: { en: 'left', zh: '向左' },
  high: { en: 'high', zh: '高' },
  low: { en: 'low', zh: '低' },
  increasing: { en: 'increasing', zh: '增大' },
  decreasing: { en: 'decreasing', zh: '减小' },
  constant: { en: 'constant', zh: '恒定' },
  open: { en: 'open', zh: '张开' },
  closed: { en: 'closed', zh: '闭合' },
}
const tv = (v: string) => t(L[v] ?? { en: v, zh: v })

function go(next: number) {
  i.value = Math.min(FRAMES.length - 1, Math.max(0, next))
}
function prev() { stop(); go(i.value - 1) }
function next() { stop(); go(i.value + 1) }
function play() {
  if (playing.value || timer) return
  playing.value = true
  timer = window.setInterval(() => {
    i.value = (i.value + 1) % FRAMES.length
  }, 1250)
}
function toggle() {
  if (playing.value) stop()
  else play()
}
function stop() {
  playing.value = false
  if (timer) { window.clearInterval(timer); timer = null }
}
watch(shown, (visible) => {
  if (!visible) return
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
  play()
})
onBeforeUnmount(stop)

function onSeek(e: Event) {
  const v = Number((e.target as HTMLInputElement).value)
  let best = 0
  let dist = Infinity
  FRAMES.forEach((f, k) => {
    const d = Math.abs(f.index - v)
    if (d < dist) { dist = d; best = k }
  })
  stop()
  i.value = best
}
function onKey(e: KeyboardEvent) {
  if (e.key === 'ArrowLeft') { e.preventDefault(); prev() }
  if (e.key === 'ArrowRight') { e.preventDefault(); next() }
}
</script>

<template>
  <section id="pyramid" class="section">
    <div class="shell">
      <SectionHead :num="PYRAMID.num" :label="PYRAMID.label" :title="PYRAMID.title" :lead="PYRAMID.lead" />

      <figure ref="viewerEl" class="fig pyr__fig">
        <FigCaption n="04" :title="{ en: 'Inside one episode, at three levels', zh: '一条片段内部，三个层级' }"
          :aside="{ en: 'FRAME-ACCURATE ANNOTATION', zh: '帧级精确标注' }" />

        <div class="viewer" tabindex="0" role="group" :aria-label="t({ en: 'Frame annotation viewer', zh: '帧标注查看器' })" @keydown="onKey">
          <div class="viewer__stage">
            <div class="viewer__image">
              <img :src="frame.image" :alt="`Frame ${frame.index}`" />
              <span class="viewer__count mono">{{ t({ en: 'Frame', zh: '帧' }) }} {{ frame.index }} / {{ PYRAMID.total }}</span>
            </div>
            <div class="viewer__controls">
              <button class="ctl" type="button" :aria-label="t({ en: 'Previous frame', zh: '上一帧' })" @click="prev">
                <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M10.8 2.6 4.6 8l6.2 5.4z" /></svg>
              </button>
              <button class="ctl ctl--play" type="button" :aria-label="playing ? t({ en: 'Pause', zh: '暂停' }) : t({ en: 'Play', zh: '播放' })" @click="toggle">
                <svg v-if="playing" viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><rect x="3.4" y="2.6" width="3" height="10.8" rx="0.7" /><rect x="9.6" y="2.6" width="3" height="10.8" rx="0.7" /></svg>
                <svg v-else viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M4.3 2.6 13 8l-8.7 5.4z" /></svg>
              </button>
              <button class="ctl" type="button" :aria-label="t({ en: 'Next frame', zh: '下一帧' })" @click="next">
                <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M5.2 2.6 11.4 8l-6.2 5.4z" /></svg>
              </button>
              <div class="timeline">
                <input class="timeline__range" type="range" min="0" :max="PYRAMID.total" step="1" :value="frame.index"
                  :style="{ '--p': frame.index / PYRAMID.total }"
                  :aria-label="t({ en: 'Scrub the episode', zh: '拖动片段进度' })" @input="onSeek" />
                <div class="timeline__ticks mono" aria-hidden="true">
                  <span v-for="f in FRAMES" :key="f.index" :style="{ left: `${(f.index / PYRAMID.total) * 100}%` }" :data-on="f.index <= frame.index" />
                </div>
              </div>
            </div>
            <p class="viewer__hint">{{ t(PYRAMID.hint) }}</p>
          </div>

          <div class="levels">
            <article class="level level--traj">
              <header class="level__head">
                <span class="level__chip mono">T</span>
                <h3>{{ t({ en: 'Trajectory level', zh: '轨迹级' }) }}</h3>
                <span class="level__scope mono">{{ t({ en: 'whole episode', zh: '整条片段' }) }}</span>
              </header>
              <p class="level__body">{{ t(PYRAMID.trajectory) }}</p>
            </article>

            <article class="level level--seg">
              <header class="level__head">
                <span class="level__chip mono">S</span>
                <h3>{{ t({ en: 'Segment level', zh: '片段级' }) }}</h3>
                <span class="level__scope mono">{{ t({ en: 'subtask span', zh: '子任务区间' }) }}</span>
              </header>
              <p class="level__body level__body--seg">{{ t(frame.segment) }}</p>
            </article>

            <article class="level level--frame">
              <header class="level__head">
                <span class="level__chip mono">F</span>
                <h3>{{ t({ en: 'Frame level', zh: '帧级' }) }}</h3>
                <span class="level__scope mono">{{ t({ en: 'left + right arm', zh: '左臂 + 右臂' }) }}</span>
              </header>
              <div class="arms">
                <div class="arm">
                  <p class="arm__name mono">{{ t({ en: 'Left arm', zh: '左臂' }) }}</p>
                  <dl class="arm__list">
                    <div><dt>{{ t({ en: 'Direction', zh: '方向' }) }}</dt><dd>{{ tv(frame.left.dir) }}</dd></div>
                    <div><dt>{{ t({ en: 'Speed', zh: '速度' }) }}</dt><dd>{{ tv(frame.left.speed) }}</dd></div>
                    <div><dt>{{ t({ en: 'Acceleration', zh: '加速度' }) }}</dt><dd>{{ tv(frame.left.acc) }}</dd></div>
                    <div><dt>{{ t({ en: 'Gripper', zh: '夹爪' }) }}</dt><dd>{{ tv(frame.left.grip) }}</dd></div>
                  </dl>
                </div>
                <div class="arm">
                  <p class="arm__name mono">{{ t({ en: 'Right arm', zh: '右臂' }) }}</p>
                  <dl class="arm__list">
                    <div><dt>{{ t({ en: 'Direction', zh: '方向' }) }}</dt><dd>{{ tv(frame.right.dir) }}</dd></div>
                    <div><dt>{{ t({ en: 'Speed', zh: '速度' }) }}</dt><dd>{{ tv(frame.right.speed) }}</dd></div>
                    <div><dt>{{ t({ en: 'Acceleration', zh: '加速度' }) }}</dt><dd>{{ tv(frame.right.acc) }}</dd></div>
                    <div><dt>{{ t({ en: 'Gripper', zh: '夹爪' }) }}</dt><dd>{{ tv(frame.right.grip) }}</dd></div>
                  </dl>
                </div>
              </div>
            </article>
          </div>
        </div>

        <p class="fig__note">
          <b>{{ t({ en: 'One clock, three descriptions.', zh: '一个时钟，三种描述。' }) }}</b>
          {{ t({ en: 'The viewer samples ten annotated frames of the 400-frame episode. The language and subtask labels stay constant across a segment; the kinematics update frame to frame.', zh: '查看器从 400 帧的片段中抽取十个已标注帧。语言与子任务标签在一段内保持不变，运动学逐帧更新。' }) }}
        </p>
      </figure>
    </div>
  </section>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
.pyr__fig { margin-top: 0.2rem; }
.viewer { display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(0, 1fr); gap: clamp(0.7rem, 0.5rem + 0.8vw, 1.1rem); outline: none; }
.viewer:focus-visible { outline: var(--focus); outline-offset: 4px; border-radius: var(--r-sm); }
.viewer__stage { min-width: 0; background: var(--surface-2); border: 1px solid var(--line); border-radius: var(--r-md); padding: 0.55rem; }
.viewer__image { position: relative; border-radius: var(--r-sm); overflow: hidden; background: var(--night); }
.viewer__image img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; }
.viewer__count { position: absolute; top: 0.5rem; left: 0.55rem; padding: 0.2rem 0.42rem; border-radius: 2px; background: rgba(14,24,34,.72); color: #e8eef4; font-size: var(--fs-mark); letter-spacing: 0.05em; backdrop-filter: blur(3px); }
.viewer__controls { display: flex; align-items: center; gap: 0.4rem; padding: 0.55rem 0.15rem 0.1rem; }
.ctl { display: grid; place-items: center; width: 25px; height: 25px; padding: 0; border: 1px solid var(--line); border-radius: 50%; background: var(--paper); color: var(--ink-soft); cursor: pointer; transition: border-color var(--dur) var(--ease), color var(--dur) var(--ease); flex: none; }
.ctl:hover { border-color: var(--ink-mute); color: var(--ink); }
.ctl svg { fill: currentColor; }
.ctl--play { width: 30px; height: 30px; border-color: var(--ink); background: var(--ink); color: var(--paper); }
.ctl--play:hover { background: var(--ink); color: var(--paper); border-color: var(--ink); }
.timeline { position: relative; flex: 1; min-width: 40px; padding: 0 0.2rem 0.25rem; }
.timeline__range { width: 100%; height: 18px; appearance: none; background: transparent; cursor: pointer; display: block; }
.timeline__range::-webkit-slider-runnable-track { height: 2px; background: linear-gradient(to right, var(--c-accent) calc(var(--p,0)*100%), var(--line-strong) calc(var(--p,0)*100%)); }
.timeline__range::-moz-range-track { height: 2px; background: var(--line-strong); }
.timeline__range::-moz-range-progress { height: 2px; background: var(--c-accent); }
.timeline__range::-webkit-slider-thumb { appearance: none; width: 10px; height: 10px; margin-top: -4px; border-radius: 50%; background: var(--c-accent); border: 0; }
.timeline__range::-moz-range-thumb { width: 10px; height: 10px; border-radius: 50%; background: var(--c-accent); border: 0; }
.timeline__ticks { position: relative; height: 7px; margin: 0 0.18rem; }
.timeline__ticks span { position: absolute; top: 0; width: 1px; height: 4px; background: var(--line-strong); transform: translateX(-50%); }
.timeline__ticks span[data-on='true'] { background: var(--c-accent); }
.viewer__hint { margin: 0.45rem 0.15rem 0; font-size: var(--fs-tick); line-height: 1.5; color: var(--ink-mute); }

.levels { display: flex; flex-direction: column; gap: 0.5rem; min-width: 0; }
.level { border: 1px solid var(--line); border-radius: var(--r-sm); background: var(--paper); padding: 0.62rem 0.7rem 0.7rem; }
.level--traj { border-top: 2px solid var(--c-blue); }
.level--seg { border-top: 2px solid var(--c-accent); }
.level--frame { border-top: 2px solid var(--c-teal); }
.level__head { display: flex; align-items: baseline; gap: 0.42rem; margin-bottom: 0.38rem; }
.level__chip { display: grid; place-items: center; width: 16px; height: 16px; border-radius: 2px; background: var(--t-blue); color: var(--c-blue); font-size: 9px; flex: none; }
.level--seg .level__chip { background: var(--t-accent); color: var(--c-accent); }
.level--frame .level__chip { background: var(--t-teal); color: var(--c-teal); }
.level__head h3 { margin: 0; font-size: var(--fs-micro); font-weight: 620; letter-spacing: -0.005em; }
.level__scope { margin-left: auto; font-size: 0.55rem; letter-spacing: 0.04em; text-transform: uppercase; color: var(--ink-mute); }
.level__body { margin: 0; font-size: var(--fs-micro); line-height: 1.55; color: var(--ink-body); }
.level__body--seg { font-weight: 550; color: var(--ink); }
.arms { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.7rem; }
.arm__name { margin: 0 0 0.22rem; font-size: 0.56rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-mute); }
.arm__list { margin: 0; }
.arm__list div { display: flex; align-items: baseline; justify-content: space-between; gap: 0.4rem; padding: 0.16rem 0; border-bottom: 1px solid var(--line); }
.arm__list div:last-child { border-bottom: 0; }
.arm__list dt { margin: 0; font-size: var(--fs-mark); color: var(--ink-mute); }
.arm__list dd { margin: 0; font-family: var(--ff-mono); font-size: 0.6rem; color: var(--ink-body); }

@media (max-width: 1024px) {
  .viewer { grid-template-columns: minmax(0, 1fr); }
  .levels { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); align-items: start; }
}
@media (max-width: 760px) {
  .levels { grid-template-columns: minmax(0, 1fr); }
}
</style>
