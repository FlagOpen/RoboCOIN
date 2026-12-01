<script setup lang="ts">
import { RELEASE, LINKS } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'
import CiteBlock from '@/components/CiteBlock.vue'
import TerminalInstall from '@/components/TerminalInstall.vue'

const { t } = useI18n()
const commandLinks = [LINKS.github, LINKS.report, LINKS.data]
</script>

<template>
  <section id="release" class="section">
    <div class="shell">
      <SectionHead :num="RELEASE.num" :label="RELEASE.label" :title="RELEASE.title" :lead="RELEASE.lead" />

      <div class="release">
        <div class="release__glow" aria-hidden="true" />
        <div class="release__inner">
          <div class="release__top">
            <p class="release__status"><i aria-hidden="true" />{{ t(RELEASE.status) }}</p>
            <div class="release__facts">
              <p v-for="f in RELEASE.facts" :key="f.label.en"><b>{{ f.value }}</b><span>{{ t(f.label) }}</span></p>
            </div>
          </div>

          <div class="release__body">
            <div class="release__start">
              <p class="release__k mono">{{ t(RELEASE.start) }}</p>
              <TerminalInstall />
            </div>
            <aside class="release__aside">
              <div class="release__qrcard"><img :src="'media/qrcode.png'" width="396" height="396" alt="RoboCOIN WeChat group QR code" loading="lazy" /></div>
              <p class="release__wechat">{{ t(RELEASE.wechat) }}</p>
              <div class="release__links">
                <a v-for="(c, i) in RELEASE.commands" :key="c.label.en" :href="commandLinks[i]" target="_blank" rel="noopener noreferrer">
                  <span>{{ t(c.label) }}</span><span aria-hidden="true">↗</span>
                </a>
              </div>
            </aside>
          </div>
          <p class="release__text release__text--foot">{{ t(RELEASE.startBody) }}</p>
        </div>
      </div>

      <div class="citation">
        <p class="citation__intro">{{ t({ en: 'If you use RoboCOIN in your work, cite the technical report:', zh: '如果在研究中使用 RoboCOIN，请引用技术报告：' }) }}</p>
        <CiteBlock />
      </div>
    </div>
  </section>
</template>

<style scoped>
.mono { font-family: var(--ff-mono); }
.release { position: relative; color: var(--ink); }
.release__glow { display: none; }
.release__inner { position: relative; }
.release__top { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 1rem; padding-bottom: 1.1rem; border-bottom: 1px solid var(--line); }
.release__status { display: flex; align-items: center; gap: 0.45rem; margin: 0; font-family: var(--ff-mono); font-size: var(--fs-tick); letter-spacing: 0.1em; text-transform: uppercase; color: var(--c-accent); }
.release__status i { width: 6px; height: 6px; border-radius: 50%; background: var(--c-accent); box-shadow: 0 0 0 3px var(--t-accent); }
.release__facts { display: flex; flex-wrap: wrap; gap: 1.6rem; }
.release__facts p { margin: 0; display: flex; align-items: baseline; gap: 0.4rem; }
.release__facts b { font-family: var(--ff-display); font-size: 1.2rem; font-weight: 500; color: var(--ink); letter-spacing: -0.02em; }
.release__facts span { font-size: var(--fs-tick); color: var(--ink-mute); }
.release__body { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(220px, 0.65fr); align-items: stretch; gap: clamp(1.2rem, 1rem + 2vw, 2.8rem); padding-top: 1.1rem; }
.release__k { margin: 0 0 0.6rem; font-size: var(--fs-tick); letter-spacing: 0.1em; text-transform: uppercase; color: var(--ink-mute); }
.release__start { display: flex; flex-direction: column; min-width: 0; }
.release__aside { display: flex; flex-direction: column; align-items: flex-start; min-width: 0; }
.release__qrcard { width: 124px; padding: 7px; border-radius: 8px; background: #fff; border: 1px solid var(--line); }
.release__qrcard img { display: block; width: 100%; height: auto; border-radius: 4px; }
.release__wechat { margin: 0.65rem 0 0; max-width: 30ch; font-size: var(--fs-mark); line-height: 1.6; color: var(--ink-mute); }
.release__links { display: flex; flex-direction: column; width: 100%; gap: 0.1rem; margin-top: auto; padding-top: 0.8rem; border-top: 1px solid var(--line); }
.release__links a { display: flex; align-items: baseline; justify-content: space-between; gap: 0.6rem; padding: 0.27rem 0; font-size: var(--fs-tick); color: var(--ink-soft); text-decoration: none; border-bottom: 1px solid transparent; transition: color var(--dur-2) var(--ease), border-color var(--dur-2) var(--ease); }
.release__links a span:last-child { color: var(--c-accent); font-size: 0.85em; }
.release__links a:hover { color: var(--ink); border-bottom-color: var(--line-strong); }
.release__text { margin: 0; max-width: 58ch; font-size: var(--fs-micro); line-height: 1.65; color: var(--ink-soft); }
.release__text--foot { margin-top: 1.1rem; padding-top: 0.9rem; border-top: 1px solid var(--line); max-width: none; }

.citation { margin-top: clamp(2rem, 1.5rem + 2vw, 3.2rem); }
.citation__intro { max-width: 68ch; margin: 0 0 0.4rem; font-size: var(--fs-small); color: var(--ink-soft); }

@media (max-width: 820px) {
  .release__body { grid-template-columns: minmax(0, 1fr); }
  .release__aside { display: grid; grid-template-columns: 124px minmax(0, 1fr); column-gap: 1rem; align-items: start; }
  .release__wechat { margin-top: 0; max-width: 40ch; }
  .release__links { grid-column: 1 / -1; margin-top: 0.9rem; }
}
@media (max-width: 560px) {
  .release__facts { gap: 1rem; }
}
</style>
