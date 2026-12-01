<script setup lang="ts">
import { DISTRIBUTION } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'
import FigCaption from '@/components/FigCaption.vue'
import RobotOrbit from '@/components/RobotOrbit.vue'
import SceneRibbon from '@/components/SceneRibbon.vue'
import SubsectionHead from '@/components/SubsectionHead.vue'
import TaxonomySection from '@/sections/TaxonomySection.vue'
import AnimatedNumber from '@/components/AnimatedNumber.vue'

const { t } = useI18n()

</script>

<template>
  <section id="distribution" class="section">
    <div class="shell">
      <SectionHead :num="DISTRIBUTION.num" :label="DISTRIBUTION.label" :title="DISTRIBUTION.title" :lead="DISTRIBUTION.lead" />

      <div id="distribution-scale" class="stats">
        <div v-for="(s, i) in DISTRIBUTION.stats" :key="i" class="stats__cell">
          <p class="stats__value"><AnimatedNumber :value="s.value" /></p>
          <p class="stats__label">{{ t(s.label) }}</p>
          <p class="stats__sub">{{ t(s.sub) }}</p>
        </div>
      </div>

      <figure class="fig dfig">
        <FigCaption :n="DISTRIBUTION.figure.num" :title="DISTRIBUTION.figure.title" :aside="DISTRIBUTION.figure.tags" />

        <div class="fig3">
          <section id="distribution-robots" class="dp dp--robots" aria-labelledby="dp-robots">
            <SubsectionHead id="dp-robots" num="02.a" :label="{ en: 'Robot distribution', zh: '机器人本体分布' }"
              :lead="{ en: '183,412 real-world trajectories from 15 robot platforms, read by body class and end effector. The rose gives each platform’s share; the rings compare dual-arm, semi-humanoid and humanoid bodies.', zh: '来自 15 个机器人平台的 183,412 条真实轨迹，按本体类型与末端执行器阅读。玫瑰图给出各平台占比，圆环比较双臂、半人形与人形本体。' }" />
            <RobotOrbit />
          </section>

          <section id="distribution-scenes" class="dp dp--scenes" aria-labelledby="dp-scenes">
            <SubsectionHead id="dp-scenes" num="02.b" :label="{ en: 'Scene distribution', zh: '场景分布' }"
              :lead="{ en: '111,143 scene tags across 16 scene classes, grouped into residential, commercial and working environments. The ribbon gives each scene’s share of the annotated corpus.', zh: '来自 16 个场景类别的 111,143 个场景标签，按住宅、商业与工作环境分组。色带给出各场景在标注语料中的占比。' }" />
            <SceneRibbon />
          </section>

        </div>

        <p class="fig__note">
          <b>{{ t({ en: 'Reading the figure.', zh: '读图。' }) }}</b>
          {{ t({ en: 'Panels (a) and (b) are parts of a whole: the rings and the ribbon both sum to 100%. Scene shares are computed from 111,143 scene tags. The action and object vocabularies are unpacked in the task taxonomy below.', zh: '图 (a) 与 (b) 表示整体构成：圆环与色带都合计为 100%。场景占比按 111,143 个场景标签计算；动作与物体词表在下面的任务分类中展开。' }) }}
        </p>
      </figure>

      <TaxonomySection />
    </div>
  </section>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); margin: 0 0 clamp(1.4rem, 1.1rem + 1.2vw, 2.2rem); }
.stats__cell { padding: 0.95rem 1rem 1rem 0; }
.stats__cell + .stats__cell { border-left: 1px solid var(--line); padding-left: 1rem; }
.stats__value { margin: 0 0 0.38rem; font-family: var(--ff-display); font-size: clamp(1.55rem, 1.2rem + 1.2vw, 2.1rem); line-height: 1; letter-spacing: -0.03em; color: var(--ink); }
.stats__label { margin: 0; font-size: var(--fs-small); color: var(--ink-body); }
.stats__sub { margin: 0.12rem 0 0; font-size: var(--fs-micro); color: var(--ink-mute); }

.dfig { margin: 0; padding-bottom: 0.4rem; }
.fig3 { position: relative; margin-top: 0.2rem; }
.fig3::before { content: ''; position: absolute; inset: 0; background: radial-gradient(55% 45% at 50% 24%, color-mix(in srgb, var(--c-blue) 4%, transparent), transparent 72%); pointer-events: none; }
.dp { padding: clamp(0.9rem, 0.7rem + 0.8vw, 1.35rem) 0 clamp(1rem, 0.8rem + 1vw, 1.5rem); border-top: 1px solid var(--line); }
.dp--robots { border-top: 0; padding-top: 0.15rem; }
.dp__head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0.25rem 1rem; margin-bottom: 0.55rem; }
.dp__title { display: flex; align-items: baseline; gap: 0.45rem; margin: 0; font-size: var(--fs-small); font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
.dp__title span { font-family: var(--ff-mono); font-size: var(--fs-tick); font-weight: 400; color: var(--c-accent); }
.dp__note { margin: 0; font-family: var(--ff-mono); font-size: var(--fs-tick); color: var(--ink-mute); letter-spacing: 0.02em; text-align: right; }

.twocharts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: clamp(1rem, 0.8rem + 1vw, 1.6rem); align-items: start; }
.chartpanel { min-width: 0; }

.charthead { display: flex; align-items: baseline; justify-content: space-between; gap: 0.6rem; margin: 0 0 0.25rem; }
.charttitle { margin: 0; font-size: var(--fs-micro); font-weight: 600; letter-spacing: -0.01em; }
.chartnote { margin: 0; font-family: var(--ff-mono); font-size: var(--fs-mark); color: var(--ink-mute); letter-spacing: 0.02em; text-align: right; }
.actionnotes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: clamp(1rem, 0.8rem + 1vw, 1.6rem); margin-top: 0.05rem; }
.actionnote { margin: 0; justify-self: center; white-space: nowrap; font-family: var(--ff-mono); font-size: 9px; line-height: 1.5; color: var(--ink-mute); letter-spacing: 0.02em; }

.threecharts { display: grid; grid-template-columns: minmax(0, 2.2fr) minmax(0, 0.225fr) minmax(0, 0.8fr); gap: clamp(0.45rem, 0.35rem + 0.4vw, 0.7rem); align-items: stretch; }
.objpanel { min-width: 0; display: flex; flex-direction: column; }


.objhead { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.1rem; margin-bottom: 0.1rem; white-space: nowrap; }
.objname { margin: 0; font-size: 11px; font-weight: 600; letter-spacing: -0.02em; }
.objshare { margin: 0; font-family: var(--ff-mono); font-size: 9px; color: var(--ink-mute); }
.objnotes { display: grid; grid-template-columns: minmax(0, 2.2fr) minmax(0, 0.225fr) minmax(0, 0.8fr); gap: clamp(0.45rem, 0.35rem + 0.4vw, 0.7rem); margin-top: 0.05rem; }
.objnote { margin: 0; justify-self: center; white-space: nowrap; font-family: var(--ff-mono); font-size: 9px; line-height: 1.5; color: var(--ink-mute); letter-spacing: 0.02em; }
.objnote:last-child { justify-self: end; }

@media (max-width: 860px) {
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stats__cell:nth-child(3) { border-left: 0; border-top: 1px solid var(--line); padding-left: 0; }
  .stats__cell:nth-child(4) { border-top: 1px solid var(--line); }
  .twocharts { grid-template-columns: minmax(0, 1fr); }
  .actionnotes { grid-template-columns: minmax(0, 1fr); justify-items: start; gap: 0.25rem; }
  .actionnote { justify-self: start; }
  .chartpanel + .chartpanel { border-left: 0; padding-left: 0; border-top: 1px solid var(--line); padding-top: 1rem; }
  .threecharts { grid-template-columns: minmax(0, 1fr); }
  .objnotes { grid-template-columns: minmax(0, 1fr); justify-items: start; gap: 0.25rem; }
  .objnote { justify-self: start; }
  .objpanel + .objpanel { border-left: 0; padding-left: 0; border-top: 1px solid var(--line); padding-top: 1rem; }
  .dp__head { display: block; }
  .dp__note { text-align: left; margin-top: 0.25rem; }
}
</style>
