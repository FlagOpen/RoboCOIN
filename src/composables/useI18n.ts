import { computed, ref, watch } from 'vue'
import type { Bi, L } from '@/content'

const STORAGE_KEY = 'robocoin.lang'
const lang = ref<L>('en')

function readInitial(): L {
  if (typeof window === 'undefined') return 'en'
  const q = new URLSearchParams(window.location.search).get('lang')
  if (q === 'zh' || q === 'en') return q
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY)
    if (saved === 'zh' || saved === 'en') return saved
  } catch { /* storage unavailable */ }
  return 'en'
}

lang.value = readInitial()

watch(lang, (v) => {
  if (typeof document !== 'undefined') document.documentElement.lang = v === 'zh' ? 'zh-CN' : 'en'
  try { window.localStorage.setItem(STORAGE_KEY, v) } catch { /* storage unavailable */ }
}, { immediate: true })

export function useI18n() {
  const t = (v: Bi): string => v[lang.value]
  const list = (v: readonly Bi[] | Record<L, readonly string[]>): readonly string[] => {
    if (Array.isArray(v)) return (v as readonly Bi[]).map((entry) => entry[lang.value])
    return (v as Record<L, readonly string[]>)[lang.value]
  }
  const toggle = () => { lang.value = lang.value === 'en' ? 'zh' : 'en' }
  return {
    lang: computed(() => lang.value),
    isZh: computed(() => lang.value === 'zh'),
    t,
    list,
    toggle,
  }
}
