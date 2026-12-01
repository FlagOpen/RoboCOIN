import { onBeforeUnmount, onMounted, ref } from 'vue'

export const READING_PROBE = 0.35

export function useScrollSpy(ids: readonly string[], probeAt?: number) {
  const active = ref<string>(ids[0] ?? '')
  const progress = ref(0)
  let ticking = false

  function measure() {
    ticking = false
    const navH = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--nav-h')) || 60
    const probe = probeAt === undefined
      ? window.scrollY + navH + 90
      : window.scrollY + Math.max(navH + 90, window.innerHeight * probeAt)

    let current = ids[0] ?? ''
    for (const id of ids) {
      const el = document.getElementById(id)
      if (!el) continue
      const top = el.getBoundingClientRect().top + window.scrollY
      if (top <= probe) current = id
    }
    active.value = current
    const doc = document.documentElement
    const max = doc.scrollHeight - window.innerHeight
    progress.value = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0
  }

  function onScroll() {
    if (ticking) return
    ticking = true
    requestAnimationFrame(measure)
  }

  onMounted(() => {
    measure()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll, { passive: true })
  })
  onBeforeUnmount(() => {
    window.removeEventListener('scroll', onScroll)
    window.removeEventListener('resize', onScroll)
  })

  return { active, progress }
}
