import { watch } from 'vue'
import { useI18n } from './useI18n'
import type { L } from '@/content'

const META: Record<L, { title: string; description: string; social: string; locale: string; alt: string; imageAlt: string }> = {
  en: {
    title: 'RoboCOIN: Open-Sourced Bimanual Robot Dataset',
    description: 'Open-source bimanual manipulation dataset: 183,412 real-world trajectories from 15 robot platforms, 16 scenarios, 421 tasks, with 3-level annotations.',
    social: '183,412 real-world bimanual trajectories from 15 robot platforms, 16 scenarios and 421 tasks — one open corpus, three annotation levels.',
    locale: 'en_US', alt: 'zh_CN',
    imageAlt: 'RoboCOIN — an open-source bimanual robot dataset from 15 platforms',
  },
  zh: {
    title: 'RoboCOIN：开源双臂机器人数据集',
    description: '开源双臂操作数据集：来自 15 个机器人平台、16 个场景、421 项任务的 183,412 条真实轨迹，并提供三层标注。',
    social: '来自 15 个机器人平台的 183,412 次真实双臂演示，覆盖 16 个场景与 421 项任务：一个开放语料库，三层标注。',
    locale: 'zh_CN', alt: 'en_US',
    imageAlt: 'RoboCOIN：来自 15 个平台的开源双臂机器人数据集',
  },
}
const SITE_URL = 'https://flagopen.github.io/RoboCOIN/'
const IMAGE_URL = `${SITE_URL}og.jpg`

function setAttr(selector: string, name: string, value: string) {
  const el = document.querySelector(selector)
  if (el) el.setAttribute(name, value)
}
function setMeta(key: string, value: string, attr: 'name' | 'property' = 'name') {
  setAttr(`meta[${attr}="${key}"]`, 'content', value)
}
function canonicalUrl(l: L): string {
  return l === 'zh' ? `${SITE_URL}?lang=zh` : SITE_URL
}
function apply(l: L) {
  if (typeof document === 'undefined') return
  const meta = META[l]
  document.documentElement.lang = l === 'zh' ? 'zh-CN' : 'en'
  document.documentElement.dir = 'ltr'
  document.title = meta.title
  setMeta('description', meta.description)
  setMeta('author', 'BAAI · AhaData Group')
  setMeta('og:title', meta.title, 'property')
  setMeta('og:description', meta.social, 'property')
  setMeta('og:locale', meta.locale, 'property')
  setMeta('og:locale:alternate', meta.alt, 'property')
  setMeta('og:image', IMAGE_URL, 'property')
  setMeta('og:image:secure_url', IMAGE_URL, 'property')
  setMeta('og:image:alt', meta.imageAlt, 'property')
  setMeta('twitter:title', meta.title)
  setMeta('twitter:description', meta.social)
  setMeta('twitter:image', IMAGE_URL)
  setMeta('twitter:image:alt', meta.imageAlt)
  const canonical = canonicalUrl(l)
  setAttr('link[rel="canonical"]', 'href', canonical)
  setMeta('og:url', canonical, 'property')
}

let started = false
function initSeo() {
  if (started || typeof document === 'undefined') return
  started = true
  const { lang } = useI18n()
  watch(lang, (l) => apply(l), { immediate: true })
}
export { initSeo }
