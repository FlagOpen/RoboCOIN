<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useInView } from '@/composables/useReveal'

const COMMAND = 'pip install robocoin'
const OUTPUT = [
  { text: 'Collecting robocoin', tone: 'muted' },
  { text: '  Downloading robocoin-0.1.0-py3-none-any.whl (18.6 MB)', tone: 'muted' },
  { text: 'Installing collected packages: robocoin', tone: 'muted' },
  { text: 'Successfully installed robocoin-0.1.0', tone: 'ok' },
  { text: '✓ 15 platforms · 183,412 episodes ready', tone: 'ok' },
] as const

const { el, shown } = useInView<HTMLDivElement>({ margin: '0px 0px -12% 0px' })
const typed = ref('')
const revealed = ref(0)
const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
let timers: number[] = []

function clearTimers() {
  for (const id of timers) window.clearTimeout(id)
  timers = []
}
function later(fn: () => void, ms: number) {
  timers.push(window.setTimeout(fn, ms))
}
function start() {
  clearTimers()
  typed.value = ''
  revealed.value = 0
  if (reduced) {
    typed.value = COMMAND
    revealed.value = OUTPUT.length
    return
  }
  later(() => typeNext(0), 280)
}
function typeNext(i: number) {
  if (i > COMMAND.length) {
    later(() => revealNext(0), 320)
    return
  }
  typed.value = COMMAND.slice(0, i)
  later(() => typeNext(i + 1), i === 0 ? 0 : 55)
}
function revealNext(i: number) {
  if (i >= OUTPUT.length) {
    later(start, 3000)
    return
  }
  revealed.value = i + 1
  later(() => revealNext(i + 1), 240)
}

watch(shown, (v) => { if (v) start() }, { immediate: true })
onBeforeUnmount(clearTimers)

const output = computed(() => OUTPUT.slice(0, revealed.value))
</script>

<template>
  <div ref="el" class="terminal" role="img" :aria-label="`Simulated terminal install: ${COMMAND}`">
    <div class="terminal__bar">
      <span class="terminal__dots" aria-hidden="true"><i class="is-red" /><i class="is-amber" /><i class="is-green" /></span>
      <span class="terminal__title">terminal · bash</span>
    </div>
    <div class="terminal__body">
      <p class="terminal__cmd"><span class="prompt" aria-hidden="true">$</span><span class="cmd">{{ typed }}</span><span class="cursor" aria-hidden="true" /></p>
      <p v-for="line in output" :key="line.text" class="terminal__out" :class="`is-${line.tone}`">{{ line.text }}</p>
    </div>
  </div>
</template>

<style scoped>
.terminal { overflow: hidden; border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; background: #080d12; box-shadow: none; font-family: var(--ff-mono); }
.terminal__bar { display: flex; align-items: center; gap: 0.65rem; padding: 0.55rem 0.8rem; background: #121b23; border-bottom: 1px solid rgba(255, 255, 255, 0.08); }
.terminal__dots { display: flex; gap: 0.32rem; }
.terminal__dots i { width: 8px; height: 8px; border-radius: 50%; }
.terminal__dots .is-red { background: #ff5f57; }
.terminal__dots .is-amber { background: #febc2e; }
.terminal__dots .is-green { background: #28c840; }
.terminal__title { font-size: 0.68rem; letter-spacing: 0.04em; color: rgba(214, 227, 238, 0.48); }
.terminal__body { min-height: 12.4rem; padding: 0.95rem 1.05rem 1.15rem; font-size: 0.78rem; line-height: 1.7; color: #d6e1eb; }
.terminal__cmd { display: flex; align-items: baseline; gap: 0.45rem; margin: 0; white-space: nowrap; overflow: hidden; }
.prompt { color: #65d39b; user-select: none; }
.cmd { color: #f0f6fc; }
.cursor { display: inline-block; width: 7px; height: 1.05em; margin-left: 1px; border-radius: 1px; background: #a9c9e8; animation: term-blink 1s steps(1) infinite; vertical-align: -0.14em; }
.terminal__out { margin: 0.42rem 0 0; font-size: 0.73rem; line-height: 1.55; color: #8fa1b1; white-space: pre-wrap; overflow-wrap: anywhere; animation: term-line 180ms ease both; }
.terminal__out.is-ok { color: #a9e3c5; }
@keyframes term-blink { 50% { opacity: 0; } }
@keyframes term-line { from { opacity: 0; transform: translateY(2px); } to { opacity: 1; transform: none; } }
@media (max-width: 560px) {
  .terminal__body { min-height: 14.5rem; font-size: 0.72rem; }
  .terminal__out { font-size: 0.68rem; }
}
@media (prefers-reduced-motion: reduce) {
  .cursor, .terminal__out { animation: none; }
}
</style>
