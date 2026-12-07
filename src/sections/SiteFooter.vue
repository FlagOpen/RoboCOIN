<script setup lang="ts">
import { FOOTER, LINKS, UI } from '@/content'
import { GROUP } from '@/data/group'
import { useI18n } from '@/composables/useI18n'

const { t } = useI18n()
function toTop() { window.scrollTo({ top: 0, behavior: 'smooth' }) }

const links = [
  { label: { en: 'Seek & Download', zh: '获取与下载' }, href: LINKS.data, external: true },
  { label: { en: 'Technical Report', zh: '技术报告' }, href: LINKS.report, external: true },
  { label: { en: 'Docs', zh: '文档' }, href: `${LINKS.github}#readme`, external: true },
  { label: { en: 'GitHub · Data usage', zh: 'GitHub · 数据使用' }, href: LINKS.github, external: true },
  { label: { en: 'GitHub · Data collection', zh: 'GitHub · 数据采集' }, href: 'https://github.com/FlagOpen/CoRobot', external: true },
  { label: { en: 'Community', zh: '社区' }, href: '#community', external: false },
] as const
</script>

<template>
  <footer class="foot">
    <div class="shell foot__inner">
      <div class="foot__cols">
        <section class="foot__col">
          <h3 class="foot__h">{{ t({ en: 'License', zh: '许可' }) }}</h3>
          <p class="foot__p">
            {{ t({ en: 'Code is released under Apache-2.0; documentation and released data are distributed under CC BY-NC 4.0. Non-commercial research and educational use is permitted with attribution; commercial use requires separate agreement.', zh: '代码以 Apache-2.0 发布；文档与已发布数据以 CC BY-NC 4.0 分发。允许带署名的非商业研究与教育用途；商业用途需另行协议。' }) }}
          </p>
          <a class="foot__license" href="https://creativecommons.org/licenses/by-nc/4.0/" target="_blank" rel="noopener noreferrer">CC BY-NC 4.0</a>
        </section>

        <section class="foot__col">
          <h3 class="foot__h">{{ t({ en: 'Data statement', zh: '数据声明' }) }}</h3>
          <p class="foot__p">
            {{ t({ en: 'Participants in all three tiers gave written informed consent before recording and could withdraw at any time. Episodes are released de-identified: no personally identifying information is included, and faces are blurred in every released view. L1, L2 and L3 follow the same consent protocol.', zh: '所有三级参与者在录制前均签署书面知情同意，并可随时退出。发布片段已去标识化：不含可识别个人信息，所有发布视图中的面部均已模糊处理。L1、L2、L3 采用相同的知情同意流程。' }) }}
          </p>
        </section>

        <section class="foot__col">
          <h3 class="foot__h">{{ t({ en: 'Contact', zh: '联系' }) }}</h3>
          <p class="foot__p">{{ t({ en: 'Corresponding authors: Shanghang Zhang, Yonghua Lin, Zhongyuan Wang and Guocai Yao.', zh: '通讯作者：仉尚航、林咏华、王仲远、姚国才。' }) }}</p>
          <p class="foot__p">{{ t({ en: 'Data access and collaboration:', zh: '数据获取与合作：' }) }}</p>
          <ul class="foot__contacts">
            <li><a href="mailto:gcyao1@baai.ac.cn">gcyao1@baai.ac.cn</a></li>
            <li><a href="mailto:shihan.wu.koorye@outlook.com">shihan.wu.koorye@outlook.com</a></li>
          </ul>
        </section>
      </div>

      <div class="foot__links">
        <h3 class="foot__h">{{ t({ en: 'Links', zh: '链接' }) }}</h3>
        <nav class="foot__nav" aria-label="Footer links">
          <a v-for="l in links" :key="l.label.en" :href="l.href"
            :target="l.external ? '_blank' : undefined" :rel="l.external ? 'noopener noreferrer' : undefined">
            {{ t(l.label) }}<span v-if="l.external" aria-hidden="true">↗</span>
          </a>
        </nav>

        <!-- The parent site. Every entry above is a release destination; this
             one is where the release comes from, so it sits on its own line in
             the accent ink. -->
        <p class="foot__parent">
          <a :href="GROUP.home" target="_blank" rel="noopener noreferrer">
            {{ t(UI.groupName) }}<span aria-hidden="true">↗</span>
          </a>
        </p>
      </div>

      <div class="foot__base">
        <p>{{ t(FOOTER.rights) }}</p>
        <button class="foot__top" type="button" @click="toTop">{{ t({ en: 'Back to top', zh: '回到顶部' }) }} ↑</button>
      </div>
    </div>
  </footer>
</template>

<style scoped>
.foot { border-top: 1px solid var(--line); background: var(--paper); padding-block: clamp(2.25rem, 1.8rem + 2.4vw, 3.6rem) 1.5rem; }
.foot__inner { display: grid; gap: clamp(1.5rem, 1.2rem + 1.4vw, 2.2rem); }
.foot__cols { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1.15fr) minmax(0, 0.95fr); gap: clamp(1.5rem, 1rem + 2.4vw, 3.6rem); }
.foot__h { margin: 0 0 0.8rem; font-family: var(--ff-mono); font-size: var(--fs-tick); font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; color: var(--ink-mute); }
.foot__p { margin: 0 0 0.55rem; font-size: var(--fs-small); line-height: 1.7; color: var(--ink-soft); }
.foot__license { display: inline-block; margin-top: 0.2rem; font-family: var(--ff-mono); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.04em; color: var(--ink); text-decoration: none; }
.foot__license:hover { text-decoration: underline; text-underline-offset: 3px; }
.foot__contacts { display: flex; flex-direction: column; gap: 0.22rem; margin: 0; padding: 0; list-style: none; }
.foot__contacts a { font-size: var(--fs-small); color: var(--c-accent); text-decoration: none; border-bottom: 1px solid transparent; }
.foot__contacts a:hover { border-bottom-color: currentColor; }

.foot__links { margin-top: clamp(1rem, 0.8rem + 0.8vw, 1.4rem); padding-top: 0.95rem; border-top: 1px solid var(--line); }
.foot__nav { display: flex; flex-wrap: wrap; gap: 0.65rem 1.7rem; }
.foot__nav a { display: inline-flex; align-items: baseline; gap: 0.28em; font-size: var(--fs-small); line-height: 1.5; color: var(--ink-soft); text-decoration: none; white-space: nowrap; }
.foot__nav a:hover { color: var(--ink); }
.foot__nav a span { color: var(--ink-mute); font-size: 0.86em; }

/* The parent site: its own line and the accent ink, so it reads as an
   affiliation rather than one more release link. */
.foot__parent { margin: 0.9rem 0 0; }
.foot__parent a {
  display: inline-flex; align-items: baseline; gap: 0.25em;
  color: var(--c-accent); font-size: var(--fs-small); line-height: 1.5;
  text-decoration: none; border-bottom: 1px solid transparent;
  transition: border-color var(--dur) var(--ease);
}
.foot__parent a:hover { border-bottom-color: currentColor; }
.foot__parent a span { font-size: 0.82em; opacity: 0.75; }

.foot__base { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem; padding-top: 1.1rem; border-top: 1px solid var(--line); }
.foot__base p { margin: 0; font-size: var(--fs-micro); color: var(--ink-mute); }
.foot__top { border: 0; background: transparent; padding: 0; color: var(--ink-mute); font: inherit; font-family: var(--ff-mono); font-size: var(--fs-tick); letter-spacing: 0.04em; cursor: pointer; }
.foot__top:hover { color: var(--ink); }

@media (max-width: 860px) {
  .foot__cols { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .foot__col:last-child { grid-column: 1 / -1; }
}
@media (max-width: 560px) {
  .foot__cols { grid-template-columns: minmax(0, 1fr); }
  .foot__col:last-child { grid-column: auto; }
  .foot__nav { gap: 0.55rem 1.2rem; }
}
</style>
