import { onBeforeUnmount, onMounted, ref } from 'vue'

export function useHeroVisible() {
  const heroVisible = ref(true)
  let io: IntersectionObserver | null = null
  onMounted(() => {
    const hero = document.getElementById('top')
    if (!hero || typeof IntersectionObserver === 'undefined') return
    io = new IntersectionObserver(([entry]) => { heroVisible.value = entry.isIntersecting && entry.intersectionRatio > 0.15 }, { threshold: [0, 0.15, 0.5, 1] })
    io.observe(hero)
  })
  onBeforeUnmount(() => { io?.disconnect(); io = null })
  return heroVisible
}
