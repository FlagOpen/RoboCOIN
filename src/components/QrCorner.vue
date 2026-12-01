<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from '@/composables/useI18n'
import { useHeroVisible } from '@/composables/useHeroVisible'

const { t } = useI18n()
const heroVisible = useHeroVisible()
const QR_SRC = 'media/qrcode.png'
const root = ref<HTMLElement | null>(null)
const open = ref(false)
const canHover = typeof window !== 'undefined' && window.matchMedia('(hover: hover)').matches

function toggle() { if (canHover) return; open.value = !open.value }
function onOutside(e: PointerEvent) {
  if (open.value && root.value && !root.value.contains(e.target as Node)) open.value = false
}
onMounted(() => document.addEventListener('pointerdown', onOutside))
onBeforeUnmount(() => document.removeEventListener('pointerdown', onOutside))
</script>

<template>
  <div ref="root" class="qr" :class="{ 'qr--open': open }" :data-hidden="heroVisible ? 'true' : 'false'">
    <button class="qr__card" type="button" :aria-expanded="open"
      :aria-label="t({ en: 'WeChat group code — hover or tap to enlarge', zh: '微信群二维码，悬停或点击放大' })"
      @click="toggle">
      <img class="qr__img" :src="QR_SRC" width="396" height="396" alt="RoboCOIN WeChat group QR code" />
      <span class="qr__cap">{{ t({ en: 'Scan to join the group', zh: '扫码加入群聊' }) }}</span>
    </button>
  </div>
</template>

<style scoped>
.qr { position: fixed; right: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap))); bottom: clamp(0.75rem, 1.2vw, 1.5rem); z-index: 45; transition: opacity var(--dur-2) var(--ease), transform var(--dur-2) var(--ease), visibility var(--dur-2) step-end; }
.qr[data-hidden='true'] { opacity: 0; transform: translateY(0.5rem); visibility: hidden; pointer-events: none; }
.qr__card { display: block; width: 84px; padding: 8px; border: 1px solid var(--line-strong); border-radius: 14px; background: #ffffff; box-shadow: var(--e-2); cursor: pointer; text-align: center; transition: width var(--dur-3) var(--ease), padding var(--dur-3) var(--ease), box-shadow var(--dur-3) var(--ease); }
.qr__card:hover { box-shadow: var(--e-3); }
.qr__img { display: block; width: 100%; height: auto; border-radius: 8px; }
.qr__cap { display: block; max-height: 0; margin-top: 0; overflow: hidden; opacity: 0; font-size: 0.72rem; font-weight: 550; line-height: 1.35; color: #43525e; transition: max-height var(--dur-3) var(--ease), margin-top var(--dur-3) var(--ease), opacity var(--dur-2) var(--ease); }
.qr:hover .qr__card, .qr__card:focus-visible, .qr--open .qr__card { width: 200px; padding: 10px; }
.qr:hover .qr__cap, .qr__card:focus-visible .qr__cap, .qr--open .qr__cap { max-height: 4em; margin-top: 8px; opacity: 1; }
@media (max-width: 560px) {
  .qr__card { width: 62px; padding: 5px; border-radius: 11px; }
  .qr:hover .qr__card, .qr__card:focus-visible, .qr--open .qr__card { width: 160px; padding: 9px; }
}
@media (max-width: 639px) { .qr { display: none; } }
@media (prefers-reduced-motion: reduce) { .qr__card, .qr__cap { transition: none; } }
@media print { .qr { display: none; } }
</style>
