<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { PLATFORMS, PLATFORM_GROUPS } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { useInView } from '@/composables/useReveal'

const { t } = useI18n()
const { el: root, shown } = useInView<HTMLDivElement>({ margin: '0px 0px -6% 0px' })

const COLORS = {
  dual: '#3a63d8',
  half: '#d94f3d',
  humanoid: '#1e9e7e',
  gripper: '#7a4fc9',
  dexterous: '#c9822a',
}
const LIGHT = {
  dual: '#7d9bf0',
  half: '#f08a73',
  humanoid: '#55c5a4',
}
// Bright solid ramps: one hue family per body class, one flat colour per body.
const RAMPS: Record<string, string[]> = {
  dual: ['#3f6fe8', '#5b8bf2', '#7aa8fb'],
  half: ['#b92e22', '#cc3a2b', '#dd4635', '#e85442', '#ef6552', '#f57764', '#fa8a76', '#fca08d', '#fdb6a6', '#ffcbbf'],
  humanoid: ['#1a8a6d', '#2fbf96'],
}
const total = computed(() => PLATFORMS.reduce((n, p) => n + p.traj, 0))
const groups = computed(() =>
  PLATFORM_GROUPS.map((g) => {
    const members = PLATFORMS.filter((p) => p.group === g.id).sort(
      (a, b) => Number(!!a.dexterous) - Number(!!b.dexterous) || b.traj - a.traj,
    )
    const traj = members.reduce((n, p) => n + p.traj, 0)
    return { ...g, members, pct: (traj / total.value) * 100, color: COLORS[g.id], light: LIGHT[g.id] }
  }),
)
const SLOT = 360 / PLATFORMS.length
const allPct = PLATFORMS.map((p) => (p.traj / total.value) * 100)
const minPct = Math.min(...allPct)
const maxPct = Math.max(...allPct)
const R_MIN = 22
const R_MAX = 40
const R_BOT = 35.5
const robots = computed(() => {
  let slot = 0
  return groups.value.flatMap((g) =>
    g.members.map((p, i) => {
      const angle = -90 + (slot + 0.5) * SLOT
      slot += 1
      const a = (angle * Math.PI) / 180
      const pct = (p.traj / total.value) * 100
      const petalR = R_MIN + ((pct - minPct) / (maxPct - minPct)) * (R_MAX - R_MIN)
      return {
        ...p,
        angle,
        petalR,
        x: 50 + R_BOT * Math.cos(a),
        y: 50 + R_BOT * Math.sin(a),
        pct,
        color: g.color,
        slotColor: RAMPS[g.id][i],
      }
    }),
  )
})
// Captions hang off the top or bottom edge of the render (`.bot__img` is 96px
// tall) and live in their own layer, so a neighbouring body can never cover them.
const BOT_HALF = 48
const labelPos = (p: { x: number; y: number }) => ({
  left: `${p.x}%`,
  top: p.y < 50
    ? `calc(${p.y}% - ${BOT_HALF}px - 0.18rem)`
    : `calc(${p.y}% + ${BOT_HALF}px + 0.18rem)`,
})
const petals = computed(() =>
  robots.value.map((p) => {
    const a0 = ((p.angle - SLOT / 2) * Math.PI) / 180
    const a1 = ((p.angle + SLOT / 2) * Math.PI) / 180
    const x0 = 50 + p.petalR * Math.cos(a0)
    const y0 = 50 + p.petalR * Math.sin(a0)
    const x1 = 50 + p.petalR * Math.cos(a1)
    const y1 = 50 + p.petalR * Math.sin(a1)
    return {
      id: p.id,
      fill: p.slotColor,
      r: p.petalR,
      d: `M 50 50 L ${x0.toFixed(2)} ${y0.toFixed(2)} A ${p.petalR.toFixed(2)} ${p.petalR.toFixed(2)} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)} Z`,
    }
  }),
)

const rosePctLabels = computed(() =>
  robots.value.map((p) => {
    const a = (p.angle * Math.PI) / 180
    const r = 25
    return { id: p.id, x: 50 + r * Math.cos(a), y: 50 + r * Math.sin(a), text: pctFmt(p.pct) }
  }),
)

const hoveredId = ref<string | null>(null)
const settled = ref(false)
let settleTimer: ReturnType<typeof setTimeout> | undefined
watch(shown, (v) => {
  if (!v) return
  window.clearTimeout(settleTimer)
  settleTimer = setTimeout(() => { settled.value = true }, 1300)
})
watch(hoveredId, (v) => { if (v) settled.value = true })
onBeforeUnmount(() => window.clearTimeout(settleTimer))
const hovered = computed(() => robots.value.find((p) => p.id === hoveredId.value) ?? null)

const endCount = computed(() => ({
  gripper: PLATFORMS.filter((p) => !p.dexterous).length,
  dexterous: PLATFORMS.filter((p) => p.dexterous).length,
}))

const platformShare = computed(() => {
  const n = endCount.value.gripper + endCount.value.dexterous
  return {
    gripper: (endCount.value.gripper / n) * 100,
    dexterous: (endCount.value.dexterous / n) * 100,
  }
})

// The rings are cut on the same 15 platform slots as the rose — a segment spans
// exactly the bodies it names, never a share of the circle. Inner ring: end
// effector, merged across body classes. Middle ring: body class. The printed
// figures stay shares (trajectories for bodies, platforms for hands).
const bodySegs = computed(() => {
  let off = 0
  return groups.value.map((g) => {
    const pct = (g.members.length / PLATFORMS.length) * 100
    const seg = { ...g, pct, share: g.pct, start: off }
    off += pct
    return seg
  })
})
const endSegs = computed(() => {
  const slotPct = 100 / PLATFORMS.length
  const segs: { key: string; pct: number; color: string }[] = []
  for (const p of robots.value) {
    const key = p.dexterous ? 'dexterous' : 'gripper'
    const last = segs[segs.length - 1]
    if (last && last.key === key) last.pct += slotPct
    else segs.push({ key, pct: slotPct, color: COLORS[key] })
  }
  return segs
})

const R_IN = 60
const R_OUT = 96
function ring(r: number, segs: { pct: number }[]) {
  const C = 2 * Math.PI * r
  let off = 0
  return segs.map((s) => {
    const item = { circ: C, dasharray: `${Math.max(0, (s.pct / 100) * C - 1.6)} ${C}`, dashoffset: -(off / 100) * C }
    off += s.pct
    return item
  })
}
const bodyArcs = computed(() => ring(R_OUT, bodySegs.value))
const endArcs = computed(() => ring(R_IN, endSegs.value))

const bodyLabels = computed(() => {
  let off = 0
  return bodySegs.value.map((g) => {
    const mid = (off + g.pct / 2) * 3.6 - 90
    off += g.pct
    const a = (mid * Math.PI) / 180
    return { ...g, x: Math.cos(a) * R_OUT, y: Math.sin(a) * R_OUT }
  })
})
const endLabels = computed(() => {
  let off = 0
  return endSegs.value.map((s) => {
    const mid = (off + s.pct / 2) * 3.6 - 90
    off += s.pct
    const a = (mid * Math.PI) / 180
    return { ...s, x: Math.cos(a) * R_IN, y: Math.sin(a) * R_IN }
  })
})
const pctFmt = (n: number) => `${n.toFixed(1)}%`
</script>

<template>
  <div ref="root" class="orbit" :class="{ 'is-in': shown, 'is-settled': settled }" :data-hovered="hoveredId ? 'true' : 'false'" @mouseleave="hoveredId = null">
    <div class="orbit__hero">
      <div class="orbit__stage">
        <svg class="orbit__rose" viewBox="0 0 100 100" aria-hidden="true">
          <defs>
            <radialGradient v-for="p in petals" :id="`roseGrad-${p.id}`" :key="`rg-${p.id}`" gradientUnits="userSpaceOnUse" cx="50" cy="50" :r="p.r">
              <stop offset="78%" :stop-color="p.fill" stop-opacity="0.95" />
              <stop offset="100%" :stop-color="p.fill" stop-opacity="0" />
            </radialGradient>
          </defs>
          <path v-for="p in petals" :key="p.id" :d="p.d" :fill="`url(#roseGrad-${p.id})`" />
          <g class="rose-labels" aria-hidden="true">
            <text v-for="l in rosePctLabels" :key="`pct-${l.id}`" :x="l.x" :y="l.y" class="rose-label">{{ l.text }}</text>
          </g>
        </svg>
        <div v-for="(p, i) in robots" :key="p.id" class="bot" :class="{ 'is-active': hoveredId === p.id }"
          :style="{ left: `${p.x}%`, top: `${p.y}%`, '--cat': p.color, '--i': i }"
          tabindex="0" role="img" :aria-label="`${p.name}, ${pctFmt(p.pct)}`"
          @mouseenter="hoveredId = p.id" @focus="hoveredId = p.id" @blur="hoveredId = null">
          <span class="bot__halo" aria-hidden="true"></span>
          <div class="bot__float">
            <img class="bot__img" :src="p.image" :alt="p.name" loading="lazy" />
          </div>
        </div>
        <!-- Captions sit in their own layer so an adjacent render can never cover them. -->
        <div class="bot-labels" aria-hidden="true">
          <span v-for="p in robots" :key="`label-${p.id}`" class="bot__name"
            :class="{ 'bot__name--above': p.y < 50, 'is-active': hoveredId === p.id }"
            :style="labelPos(p)">{{ p.name }}</span>
        </div>
      </div>

      <div class="orbit__donut">
        <svg viewBox="-130 -130 260 260" role="img" :aria-label="t({ en: 'End-effector ring and body-class ring, cut on the same platform slots as the rose', zh: '末端执行器环与本体类型环，均按玫瑰图相同的平台扇区划分' })">
          <circle r="114" fill="var(--paper)" />
          <g class="arcs--outer">
            <circle v-for="(s, i) in bodySegs" :key="s.id" class="arc arc--outer" r="96" fill="none" :stroke="s.color" stroke-width="34"
              :stroke-dasharray="bodyArcs[i].dasharray"
              :stroke-dashoffset="bodyArcs[i].dashoffset"
              :style="{ strokeWidth: shown ? 34 : 0, transitionDelay: `${180 + i * 90}ms` }"
              transform="rotate(-90)" />
          </g>
          <circle v-for="(s, i) in endSegs" :key="`${s.key}-${i}`" class="arc arc--inner" r="60" fill="none" :stroke="s.color" stroke-width="36"
            :stroke-dasharray="endArcs[i].dasharray"
            :stroke-dashoffset="endArcs[i].dashoffset"
            :style="{ strokeWidth: shown ? 36 : 0, transitionDelay: `${i * 110}ms` }"
            transform="rotate(-90)" />
          <g v-for="l in bodyLabels" :key="`body-${l.id}`">
            <text :x="l.x" :y="l.y" text-anchor="middle" class="ring-pct">{{ pctFmt(l.share) }}</text>
          </g>
          <g v-for="(l, i) in endLabels" :key="`end-${l.key}-${i}`">
            <text :x="l.x" :y="l.y" text-anchor="middle" class="ring-pct ring-pct--inner">{{ pctFmt(l.pct) }}</text>
          </g>
        </svg>
        <Transition name="swap" mode="out-in">
          <div v-if="hovered" :key="hovered.id" class="donut__center" aria-live="polite">
            <span class="dc-pct" :style="{ color: hovered.color }">{{ pctFmt(hovered.pct) }}</span>
            <span class="dc-name">{{ hovered.name }}</span>
          </div>
          <div v-else key="all" class="donut__center">
            <span class="dc-big">15</span>
            <span class="dc-small">{{ t({ en: 'bodies', zh: '种本体' }) }}</span>
            <span class="dc-total">100%</span>
          </div>
        </Transition>
      </div>

      <div class="orbit__legend orbit__legend--inner">
        <span v-for="g in groups" :key="`inner-${g.id}`">
          <i :style="{ background: g.color }"></i>{{ t(g.label) }}<em>{{ pctFmt(g.pct) }}</em>
        </span>
      </div>
      <div class="orbit__legend">
        <span><i :style="{ background: COLORS.gripper }"></i>{{ t({ en: 'Gripper', zh: '夹爪' }) }}<em>{{ pctFmt(platformShare.gripper) }}</em></span>
        <span><i :style="{ background: COLORS.dexterous }"></i>{{ t({ en: 'Dexterous hand', zh: '灵巧手' }) }}<em>{{ pctFmt(platformShare.dexterous) }}</em></span>
      </div>
    </div>

    <aside class="orbit__side">
      <div class="orbit__key">
      <div v-for="g in groups" :key="g.id" class="keygroup" :class="{ 'keygroup--wide': g.id === 'half' }">
        <p class="keygroup__head"><i :style="{ background: g.color }"></i>{{ t(g.label) }}<em>{{ pctFmt(g.pct) }}</em></p>
        <ul>
          <li v-for="p in g.members" :key="p.id">
            <button type="button" :class="{ 'is-on': hoveredId === p.id }"
              @mouseenter="hoveredId = p.id" @focus="hoveredId = p.id" @click="hoveredId = p.id" @blur="hoveredId = null">
              <img class="keyimg" :src="p.image" alt="" loading="lazy" />
              <span class="keyname">{{ p.name }}</span>
              <span v-if="p.dexterous" class="dextag">{{ t({ en: 'dex', zh: '灵巧' }) }}</span>
              <span class="keypct">{{ pctFmt((p.traj / total) * 100) }}</span>
            </button>
          </li>
        </ul>
      </div>
    </div>
    </aside>
    <p class="orbit__caption">{{ t({ en: 'Outer rose: one petal per platform, radius = trajectory share; bodies orbit over the rose. Center: platform total. Inner ring: end effector; middle ring: body class. All three follow the same platform slots, so an arc spans exactly the bodies it names — body figures are trajectory shares, hand figures platform shares.', zh: '外圈玫瑰图每瓣对应一个平台，半径表示轨迹占比，本体环绕在玫瑰图上；中心为平台总数；内圈为末端执行器，中圈为本体类型；三层共用同样的平台扇区，每段弧正好对应它所指的本体——本体环标注轨迹占比，末端执行器环标注平台占比。' }) }}</p>
  </div>
</template>

<style scoped>
.orbit { --ring-alpha: 0.86; position: relative; display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.65fr); gap: clamp(1.1rem, 0.9rem + 1vw, 1.5rem); align-items: stretch; }
.orbit__hero { position: relative; width: min(100%, 600px); aspect-ratio: 1; margin: 0 auto; }
.orbit__stage { position: absolute; inset: 0; }
.orbit__rose { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }

.orbit__glow { position: absolute; border-radius: 50%; filter: blur(54px); pointer-events: none; opacity: .7; animation: drift 13s ease-in-out infinite alternate; }
.orbit__glow--dual { top: 2%; right: 4%; width: 340px; height: 320px; background: radial-gradient(closest-side, rgba(66,88,168,.22), rgba(66,88,168,0) 72%); }
.orbit__glow--half { left: 0; bottom: 2%; width: 380px; height: 380px; background: radial-gradient(closest-side, rgba(168,72,54,.20), rgba(168,72,54,0) 72%); animation-delay: -4s; }
.orbit__glow--humanoid { right: 2%; bottom: 12%; width: 280px; height: 280px; background: radial-gradient(closest-side, rgba(47,127,107,.18), rgba(47,127,107,0) 72%); animation-delay: -8s; }
@keyframes drift { from { transform: translate3d(0, 0, 0) scale(1); } to { transform: translate3d(12px, -10px, 0) scale(1.06); } }

.orbit__donut { position: absolute; left: 50%; top: 50%; width: min(290px, 49%); transform: translate(-50%, -50%); }
.orbit__donut svg { display: block; width: 100%; height: auto; overflow: visible; }
.arc { opacity: var(--ring-alpha); transition: stroke-width 1.1s cubic-bezier(0.16, 1, 0.3, 1), opacity .5s ease; }
.arcs--outer { opacity: 1; }

.ring-pct { dominant-baseline: middle; fill: #fff; font-family: var(--ff-mono); font-size: 13px; letter-spacing: 0.01em; paint-order: stroke; stroke: rgba(16, 26, 36, 0.5); stroke-width: 0.55px; opacity: 0; transition: opacity .6s ease .9s; }
.ring-pct--inner { font-size: 12px; }
.orbit.is-in .ring-pct { opacity: .94; }
.donut__center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 0 20%; pointer-events: none; }
.dc-big { font-family: var(--ff-display); font-size: 46px; line-height: 0.9; letter-spacing: -0.045em; color: var(--ink); }
.dc-small { margin-top: 0.35rem; font-family: var(--ff-mono); font-size: 7px; letter-spacing: 0.16em; text-transform: uppercase; color: var(--ink-mute); }
.dc-total { margin-top: 0.22rem; font-family: var(--ff-mono); font-size: 6.5px; letter-spacing: 0.08em; color: var(--ink-mute); }
.dc-pct { font-family: var(--ff-display); font-size: 27px; line-height: 1; letter-spacing: -0.03em; }
.dc-name { margin-top: 0.3rem; font-size: 0.6rem; line-height: 1.2; color: var(--ink-soft); max-width: 11ch; }
.swap-enter-active, .swap-leave-active { transition: opacity .18s ease, transform .18s ease; }
.swap-enter-from { opacity: 0; transform: translateY(3px); }
.swap-leave-to { opacity: 0; transform: translateY(-3px); }

.bot { position: absolute; transform: translate(-50%, -50%); opacity: 0; transition: opacity .5s ease, filter .2s ease; transition-delay: calc(var(--i) * 50ms); outline: none; cursor: default; }
.orbit.is-in .bot { opacity: 1; }
.orbit.is-settled .bot { transition-delay: 0ms; }
.orbit[data-hovered='true'] .bot:not(.is-active) { opacity: 0.22; filter: saturate(0.4); }
.bot__float { animation: bob 6s ease-in-out infinite alternate; animation-delay: calc(var(--i) * -0.55s); }
@keyframes bob { from { transform: translateY(-2px); } to { transform: translateY(4px); } }
.bot:hover .bot__float, .bot:focus-visible .bot__float, .bot.is-active .bot__float { animation-play-state: paused; }
.bot__img { display: block; height: 96px; width: auto; max-width: 112px; object-fit: contain; filter: drop-shadow(0 7px 11px rgba(20,32,43,.24)); transition: transform .25s var(--ease-out), filter .25s ease; }
.bot:hover .bot__img, .bot:focus-visible .bot__img, .bot.is-active .bot__img { transform: scale(1.08) translateY(-2px); filter: drop-shadow(0 12px 18px rgba(20,32,43,.3)); }
.bot__halo { position: absolute; left: 50%; top: 50%; width: 100px; height: 100px; transform: translate(-50%, -50%) scale(.75); border-radius: 50%; background: color-mix(in srgb, var(--cat) 15%, transparent); opacity: 0; transition: opacity .25s ease, transform .25s var(--ease-out); }
.bot.is-active .bot__halo, .bot:hover .bot__halo { opacity: 1; transform: translate(-50%, -50%) scale(1); }
.bot:focus-visible { outline: var(--focus); outline-offset: 4px; border-radius: 4px; }
.bot-labels { position: absolute; inset: 0; z-index: 4; pointer-events: none; opacity: 0; transition: opacity .45s ease .35s; }
.orbit.is-in .bot-labels { opacity: 1; }
.bot__name { position: absolute; transform: translateX(-50%); width: max-content; max-width: none; padding: 0.12rem 0.3rem; border-radius: 2px; background: color-mix(in srgb, var(--paper) 84%, transparent); color: var(--ink-soft); font-size: 0.6rem; line-height: 1.15; text-align: center; white-space: nowrap; pointer-events: none; box-shadow: 0 1px 2px rgba(20, 32, 43, 0.08); transition: opacity .2s ease, filter .2s ease; }
.bot__name--above { transform: translate(-50%, -100%); }
.orbit[data-hovered='true'] .bot__name:not(.is-active) { opacity: 0.22; filter: saturate(0.4); }
.rose-labels { pointer-events: none; }
.rose-label { fill: #fff; stroke: rgba(20, 32, 43, 0.62); stroke-width: 0.32px; paint-order: stroke; font-family: var(--ff-mono); font-size: 2.4px; font-weight: 600; letter-spacing: 0.01em; text-anchor: middle; dominant-baseline: middle; }

.orbit__legend { position: absolute; right: 0; bottom: 0; z-index: 6; display: flex; flex-direction: column; gap: 0.2rem; padding: 0.45rem 0.55rem; border-radius: 6px; background: color-mix(in srgb, var(--paper) 90%, transparent); box-shadow: 0 1px 2px rgba(20, 32, 43, 0.08); font-size: var(--fs-micro); color: var(--ink-soft); }
.orbit__legend span { display: flex; align-items: baseline; gap: 0.35rem; white-space: nowrap; }
.orbit__legend i { width: 7px; height: 7px; border-radius: 1px; align-self: center; opacity: var(--ring-alpha); }
.orbit__legend--inner { left: 0; right: auto; }
.orbit__legend em { margin-left: 0.15rem; font-style: normal; font-family: var(--ff-mono); font-size: var(--fs-mark); color: var(--ink-mute); }
.orbit__caption { grid-column: 1 / -1; margin: 0.1rem 0 0; padding-top: 0.55rem; border-top: 1px solid var(--line); font-size: var(--fs-mark); line-height: 1.55; color: var(--ink-mute); }
.orbit__side { min-width: 0; display: flex; flex-direction: column; }
.orbit__key { display: flex; flex-direction: column; flex: 1; justify-content: space-between; gap: 0.45rem; padding-top: 0; border-top: 0; }
.keygroup { min-width: 0; }
.keygroup__head { display: flex; align-items: baseline; gap: 0.35rem; margin: 0 0 0.2rem; padding-bottom: 0.2rem; border-bottom: 1px solid var(--line); font-family: var(--ff-mono); font-size: 0.72rem; letter-spacing: 0.04em; text-transform: uppercase; color: var(--ink-soft); }
.keygroup__head i { width: 6px; height: 6px; border-radius: 50%; flex: none; opacity: var(--ring-alpha); }
.keygroup__head b { font-weight: 400; color: var(--ink-mute); }
.keygroup__head em { margin-left: auto; font-style: normal; color: var(--ink-mute); }
.keygroup ul { list-style: none; margin: 0; padding: 0; }
.keygroup--wide ul { display: grid; grid-template-columns: minmax(0, 1fr); column-gap: 1.1rem; }
.keygroup li { min-width: 0; }
.keygroup button { display: flex; align-items: center; gap: 0.4rem; width: 100%; padding: 0.13rem 0.22rem; margin: 0 -0.2rem; border: 0; border-radius: 2px; background: transparent; font: inherit; text-align: left; color: var(--ink-body); cursor: pointer; transition: background .15s ease, color .15s ease; }
.keygroup button:hover, .keygroup button.is-on { background: var(--surface-2); color: var(--ink); }
.keygroup button:focus-visible { outline: var(--focus); outline-offset: 1px; }
.keyimg { width: 24px; height: 30px; object-fit: contain; flex: none; opacity: .9; }
.keyname { font-size: 0.72rem; line-height: 1.2; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dextag { font-family: var(--ff-mono); font-size: 0.53rem; letter-spacing: 0.05em; text-transform: uppercase; color: #a86a26; border: 1px solid color-mix(in srgb, #a86a26 28%, transparent); border-radius: 2px; padding: 0 0.2rem; line-height: 1.5; white-space: nowrap; }
.keypct { margin-left: auto; font-family: var(--ff-mono); font-size: 0.68rem; color: var(--ink-mute); white-space: nowrap; }

@media (max-width: 1100px) {
  .orbit { grid-template-columns: minmax(0, 1fr); }
  .orbit__hero { width: min(100%, 600px); aspect-ratio: 1; }
  .orbit__side { height: auto; }
  .orbit__caption { margin-top: 0.2rem; }
  .orbit__key { grid-template-columns: minmax(0, 1fr); }
  .keygroup--wide ul { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .orbit__side { max-width: 720px; margin: 0 auto; width: 100%; }
}
@media (max-width: 860px) {
  .orbit__hero { height: auto; aspect-ratio: auto; }
  .orbit__stage { display: none; }
  .orbit__legend { display: none; }
  .orbit__donut { position: relative; left: auto; top: auto; width: 200px; margin: 0 auto 0.6rem; transform: none; }
  .orbit__donut .dc-big { font-size: 38px; }
  .orbit__key { gap: 0.8rem; }
  .keygroup--wide ul { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .keyimg { width: 22px; height: 27px; object-fit: contain; flex: none; opacity: .9; }
  .keyname { font-size: 0.7rem; }
}
@media (max-width: 420px) {
  .keygroup--wide ul { grid-template-columns: minmax(0, 1fr); }
}
@media (prefers-reduced-motion: reduce) {
  .orbit__glow, .bot__float { animation: none; }
  .arc, .bot, .ring-pct { transition: none; }
}
</style>
