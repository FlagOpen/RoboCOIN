import { computed, ref } from 'vue'

export type ThemeMode = 'system' | 'light' | 'dark'

const STORAGE_KEY = 'robocoin-theme'
const mode = ref<ThemeMode>('system')
const systemDark = ref(false)
const resolved = computed<'light' | 'dark'>(() =>
  mode.value === 'dark' || (mode.value === 'system' && systemDark.value) ? 'dark' : 'light',
)

let mq: MediaQueryList | null = null
let started = false

function apply() {
  if (typeof document === 'undefined') return
  const theme = resolved.value
  const root = document.documentElement
  root.dataset.theme = theme
  root.dataset.themeMode = mode.value
  root.style.colorScheme = theme
  const meta = document.querySelector('meta[name="theme-color"]')
  if (meta) meta.setAttribute('content', theme === 'dark' ? '#0b131b' : '#ffffff')
}

function setMode(next: ThemeMode) {
  mode.value = next
  try { localStorage.setItem(STORAGE_KEY, next) } catch { /* private mode */ }
  apply()
}

function toggle() { setMode(resolved.value === 'dark' ? 'light' : 'dark') }

function initTheme() {
  if (started) return
  started = true
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (stored === 'light' || stored === 'dark' || stored === 'system') mode.value = stored
  } catch { /* ignore */ }
  if (typeof window === 'undefined' || !window.matchMedia) { apply(); return }
  mq = window.matchMedia('(prefers-color-scheme: dark)')
  systemDark.value = mq.matches
  const onChange = (e: MediaQueryListEvent) => {
    systemDark.value = e.matches
    if (mode.value === 'system') apply()
  }
  mq.addEventListener?.('change', onChange)
  apply()
}

export function useTheme() {
  initTheme()
  return { mode, systemDark, resolved, setMode, toggle }
}

export { initTheme }
