<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import { FRAMEWORK } from '@/content'
import type { Bi } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { useInView } from '@/composables/useReveal'
import SectionHead from '@/components/SectionHead.vue'
import FigCaption from '@/components/FigCaption.vue'

const { t } = useI18n()
const { el: root, shown } = useInView<HTMLDivElement>({ margin: '0px 0px -6% 0px' })

const META: Record<string, { color: string; role: Bi; tags: string[] }> = {
  collect: { color: '#2f5f9b', role: { en: 'capture & teleoperate', zh: '采集与遥操作' }, tags: ['15 platforms', 'teleoperation', 'one protocol'] },
  convert: { color: '#1f5f96', role: { en: 'RLDS · HDF5 · LeRobot', zh: 'RLDS · HDF5 · LeRobot' }, tags: ['RLDS', 'HDF5', 'LeRobot'] },
  forge: { color: '#6a4c9c', role: { en: 'RTML · QA · annotation', zh: 'RTML · 质检 · 标注' }, tags: ['RTML', 'quality gates', 'auto-label', 'human review'] },
  corpus: { color: '#2f7f6b', role: { en: 'one corpus · three levels', zh: '一个语料库 · 三层标注' }, tags: ['180K+', '421 tasks', 'three annotation levels'] },
  manage: { color: '#3f7d8c', role: { en: 'search · extract · download', zh: '检索 · 抽取 · 下载' }, tags: ['atomic storage', 'search', 'extract', 'download'] },
  train: { color: '#99505b', role: { en: 'OpenPI · RDT · ACT', zh: 'OpenPI · RDT · ACT' }, tags: ['OpenPI', 'RDT', 'ACT', 'custom'] },
}

const nodes = FRAMEWORK.modules.map((m) => ({ ...m, ...META[m.id] }))
const activeId = ref<string | null>('collect')
const readoutEl = ref<HTMLElement | null>(null)
const activeIndex = computed(() => nodes.findIndex((n) => n.id === activeId.value))
const active = computed(() => (activeIndex.value >= 0 ? nodes[activeIndex.value] : null))
const canHover = typeof window !== 'undefined' && window.matchMedia('(hover: hover)').matches

function enter(id: string) {
  if (canHover) activeId.value = id
}
function focusNode(id: string) {
  if (canHover) activeId.value = id
}
function activate(id: string) {
  if (canHover) return
  activeId.value = activeId.value === id ? null : id
  if (activeId.value) nextTick(() => readoutEl.value?.scrollIntoView({ behavior: 'smooth', block: 'center' }))
}
</script>

<template>
  <section id="framework" class="section">
    <div class="shell">
      <SectionHead :num="FRAMEWORK.num" :label="FRAMEWORK.label" :title="FRAMEWORK.title" :lead="FRAMEWORK.lead" />

      <figure class="fig flowfig">
        <FigCaption :n="FRAMEWORK.figure.num" :title="FRAMEWORK.figure.title" :aside="FRAMEWORK.figure.tags" />

        <div ref="root" class="flow" :class="{ 'is-in': shown }" @keydown.esc="activeId = null">
          <div class="flow__meta">
            <p><span class="mk">{{ t({ en: 'Input', zh: '输入' }) }}</span><b>{{ t({ en: '15 robot platforms', zh: '15 个机器人平台' }) }}</b></p>
            <p class="flow__meta-mid">{{ t({ en: 'one protocol · one schema · one corpus', zh: '一套协议 · 一套模式 · 一个语料库' }) }}</p>
            <p><span class="mk">{{ t({ en: 'Output', zh: '输出' }) }}</span><b>{{ t({ en: 'policies & tooling', zh: '策略与工具链' }) }}</b></p>
          </div>

          <div class="flow__track" role="list">
            <template v-for="(n, i) in nodes" :key="n.id">
              <div class="flow__step" :class="{ 'is-active': activeId === n.id }" :style="{ '--c': n.color, '--i': i }" role="listitem">
                <button class="step__btn" type="button" :aria-expanded="activeId === n.id" aria-controls="flow-readout"
                  :aria-label="`${n.name} — ${t(n.role)}`"
                  @mouseenter="enter(n.id)" @focus="focusNode(n.id)" @click="activate(n.id)">
                  <span class="step__num" aria-hidden="true">{{ String(i + 1).padStart(2, '0') }}</span>
                  <span class="step__icon" aria-hidden="true">
                    <svg v-if="n.id === 'collect'" viewBox="0 0 24 24" width="22" height="22">
                      <rect x="3" y="7" width="18" height="12" rx="2" />
                      <circle cx="12" cy="13" r="3.4" />
                      <path d="M8 7l1.4-2h5.2L16 7" />
                    </svg>
                    <svg v-else-if="n.id === 'convert'" viewBox="0 0 24 24" width="22" height="22">
                      <path d="M4 8h13l-3.2-3.2M20 16H7l3.2 3.2" />
                    </svg>
                    <svg v-else-if="n.id === 'forge'" viewBox="0 0 24 24" width="22" height="22">
                      <path d="M12 3.5l1.9 5.2 5.2 1.9-5.2 1.9L12 17.7l-1.9-5.2L4.9 10.6l5.2-1.9z" />
                      <path d="M18.5 16.5v3M17 18h3" />
                    </svg>
                    <svg v-else-if="n.id === 'corpus'" viewBox="0 0 24 24" width="22" height="22">
                      <ellipse cx="12" cy="6" rx="7" ry="3" />
                      <path d="M5 6v6c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12v6c0 1.7 3.1 3 7 3s7-1.3 7-3v-6" />
                    </svg>
                    <svg v-else-if="n.id === 'manage'" viewBox="0 0 24 24" width="22" height="22">
                      <circle cx="10.5" cy="10.5" r="5.5" />
                      <path d="m15 15 4.5 4.5M3 21h7M4 17h5" />
                    </svg>
                    <svg v-else viewBox="0 0 24 24" width="22" height="22">
                      <rect x="7" y="7" width="10" height="10" rx="2" />
                      <path d="M9 3v4M12 3v4M15 3v4M9 17v4M12 17v4M15 17v4M3 9h4M3 12h4M3 15h4M17 9h4M17 12h4M17 15h4" />
                    </svg>
                  </span>
                  <span class="step__name">{{ n.name }}</span>
                  <span class="step__role">{{ t(n.role) }}</span>
                </button>
              </div>
              <span v-if="i < nodes.length - 1" class="flow__arrow" aria-hidden="true" />
            </template>
          </div>

          <div id="flow-readout" ref="readoutEl" class="flow__readout" aria-live="polite">
            <Transition name="readout" mode="out-in">
              <div v-if="active" :key="active.id" class="readout" :style="{ '--c': active.color }">
                <div class="readout__main">
                  <p class="readout__k">{{ t({ en: 'Step', zh: '步骤' }) }} {{ String(activeIndex + 1).padStart(2, '0') }} · {{ active.name }}</p>
                  <h3 class="readout__name">{{ active.name }}</h3>
                  <p class="readout__desc">{{ t(active.desc) }}</p>
                </div>
                <dl class="readout__io">
                  <div><dt>{{ t({ en: 'Input', zh: '输入' }) }}</dt><dd>{{ t(active.io.in) }}</dd></div>
                  <div><dt>{{ t({ en: 'Output', zh: '输出' }) }}</dt><dd>{{ t(active.io.out) }}</dd></div>
                </dl>
                <ul class="readout__tags">
                  <li v-for="tag in active.tags" :key="tag">{{ tag }}</li>
                </ul>
              </div>
              <p v-else key="idle" class="readout__idle">
                {{ t({ en: 'Hover or tap a step to inspect its interface. Six modules; each can run on its own.', zh: '悬停或点击任一步骤，查看其输入、输出与职责。六个模块都可以独立运行。' }) }}
              </p>
            </Transition>
          </div>
        </div>
      </figure>
    </div>
  </section>
</template>

<style scoped>
.flowfig { padding-bottom: 0.6rem; }
.flow { position: relative; padding-top: 0.1rem; }
.flow__meta { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0.3rem 1rem; padding-bottom: 1.1rem; border-bottom: 1px solid var(--line); }
.flow__meta p { display: flex; align-items: baseline; gap: 0.4rem; margin: 0; font-family: var(--ff-mono); font-size: var(--fs-mark); letter-spacing: 0.04em; color: var(--ink-mute); }
.flow__meta b { font-weight: 400; color: var(--ink-soft); font-size: var(--fs-tick); }
.flow__meta .mk { text-transform: uppercase; letter-spacing: 0.12em; color: var(--c-accent); }
.flow__meta-mid { color: var(--ink-mute); font-size: var(--fs-mark) !important; }

.flow__track { display: flex; align-items: flex-start; padding: 1.4rem 0 1.2rem; }
.flow__step { flex: none; width: 5.8rem; text-align: center; opacity: 0; transform: translateY(5px); transition: opacity .5s ease, transform .5s var(--ease-out); transition-delay: calc(var(--i) * 55ms); }
.flow.is-in .flow__step { opacity: 1; transform: none; }
.step__btn { display: flex; flex-direction: column; align-items: center; gap: 0; width: 100%; padding: 0; border: 0; background: transparent; font: inherit; color: inherit; cursor: pointer; text-align: center; }
.step__btn:focus-visible { outline: var(--focus); outline-offset: 5px; border-radius: 4px; }
.step__num { font-family: var(--ff-mono); font-size: var(--fs-mark); letter-spacing: 0.08em; color: var(--ink-mute); margin-bottom: 0.45rem; transition: color .2s ease; }
.step__icon { display: grid; place-items: center; width: 3.4rem; height: 3.4rem; border: 1px solid color-mix(in srgb, var(--c) 26%, transparent); border-radius: 50%; background: color-mix(in srgb, var(--c) 7%, var(--paper)); color: var(--c); transition: background .2s ease, transform .2s var(--ease-out), box-shadow .2s ease; }
.step__icon svg { fill: none; stroke: currentColor; stroke-width: 1.5; stroke-linecap: round; stroke-linejoin: round; }
.step__name { margin-top: 0.55rem; font-size: 0.78rem; font-weight: 600; letter-spacing: -0.01em; color: var(--ink); }
.step__role { margin-top: 0.14rem; font-family: var(--ff-mono); font-size: 0.54rem; line-height: 1.35; letter-spacing: 0.01em; color: var(--ink-mute); max-width: 9rem; }
.flow__step:hover .step__icon, .flow__step.is-active .step__icon { background: color-mix(in srgb, var(--c) 15%, var(--paper)); transform: translateY(-2px); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c) 9%, transparent); }
.flow__step:hover .step__num, .flow__step.is-active .step__num { color: var(--c); }
.flow__step.is-active .step__name { color: var(--c); }

.flow__arrow { flex: 1; min-width: 1.3rem; display: flex; align-items: center; margin-top: 2.45rem; opacity: 0; transition: opacity .4s ease; transition-delay: calc(var(--i, 0) * 55ms + 220ms); }
.flow.is-in .flow__arrow { opacity: 1; }
.flow__arrow::before { content: ''; flex: 1; height: 1px; background: repeating-linear-gradient(90deg, color-mix(in srgb, var(--ink-mute) 42%, transparent) 0 4px, transparent 4px 9px); background-size: 9px 1px; animation: flowdash 18s linear infinite; }
.flow__arrow::after { content: ''; width: 5px; height: 5px; border-top: 1px solid color-mix(in srgb, var(--ink-mute) 55%, transparent); border-right: 1px solid color-mix(in srgb, var(--ink-mute) 55%, transparent); transform: rotate(45deg); margin-left: -1px; }
@keyframes flowdash { to { background-position: 9px 0; } }

.flow__readout { min-height: 9.2rem; border-top: 1px solid var(--line); padding-top: 0.9rem; }
.readout { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(0, 0.7fr) minmax(0, 0.6fr); gap: clamp(1rem, 0.7rem + 1.4vw, 2.2rem); align-items: start; border-top: 2px solid var(--c); margin-top: -1.05rem; padding-top: 0.9rem; }
.readout__k { margin: 0 0 0.28rem; font-family: var(--ff-mono); font-size: var(--fs-tick); letter-spacing: 0.06em; color: var(--c); }
.readout__name { margin: 0 0 0.35rem; font-size: var(--fs-h4); letter-spacing: -0.015em; color: var(--ink); }
.readout__desc { margin: 0; max-width: 55ch; font-size: var(--fs-micro); line-height: 1.6; color: var(--ink-body); }
.readout__io { margin: 0; display: grid; gap: 0.5rem; }
.readout__io div { display: grid; gap: 0.15rem; padding-bottom: 0.4rem; border-bottom: 1px solid var(--line); }
.readout__io dt { font-family: var(--ff-mono); font-size: 0.55rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--ink-mute); }
.readout__io dd { margin: 0; font-size: var(--fs-micro); color: var(--ink-body); }
.readout__tags { display: flex; flex-wrap: wrap; gap: 0.28rem; list-style: none; margin: 0; padding: 0; align-content: flex-start; }
.readout__tags li { padding: 0.18rem 0.38rem; border: 1px solid var(--line); border-radius: 2px; font-family: var(--ff-mono); font-size: var(--fs-mark); color: var(--ink-soft); background: var(--surface-2); }
.readout__idle { margin: 0; padding-top: 0.25rem; font-family: var(--ff-mono); font-size: var(--fs-micro); line-height: 1.6; color: var(--ink-mute); max-width: 74ch; }
.readout-enter-active, .readout-leave-active { transition: opacity .18s ease, transform .18s ease; }
.readout-enter-from { opacity: 0; transform: translateY(3px); }
.readout-leave-to { opacity: 0; transform: translateY(-3px); }

@media (max-width: 900px) {
  .flow__meta-mid { display: none; }
  .flow__track { flex-direction: column; align-items: center; padding: 1.3rem 0 1rem; }
  .flow__step { width: 100%; max-width: 18rem; }
  .flow__arrow { flex: none; width: 1px; height: 1.4rem; min-width: 0; margin: 0; flex-direction: column; align-items: center; justify-content: center; }
  .flow__arrow::before { width: 1px; height: 100%; flex: none; background: repeating-linear-gradient(180deg, color-mix(in srgb, var(--ink-mute) 42%, transparent) 0 4px, transparent 4px 9px); background-size: 1px 9px; animation: flowdash-y 18s linear infinite; }
  .flow__arrow::after { transform: rotate(135deg); margin: -1px 0 0; }
  .readout { grid-template-columns: minmax(0, 1fr); gap: 1rem; }
  .readout__io { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .flow__readout { min-height: 12rem; }
}
@keyframes flowdash-y { to { background-position: 0 9px; } }
@media (max-width: 520px) {
  .flow__meta { justify-content: flex-start; gap: 0.3rem 1.2rem; }
  .readout__io { grid-template-columns: minmax(0, 1fr); }
  .flow__readout { min-height: 16rem; }
  .flowfig :deep(.figcap__aside) { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  .flow__step { opacity: 1; transform: none; transition: none; }
  .flow__arrow { opacity: 1; transition: none; }
  .flow__arrow::before { animation: none; }
  .step__icon, .step__num { transition: none; }
}
</style>
