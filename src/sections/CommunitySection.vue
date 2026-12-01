<script setup lang="ts">
import { COMMUNITY, INSTITUTIONS } from '@/content'
import { useI18n } from '@/composables/useI18n'
import SectionHead from '@/components/SectionHead.vue'

const { t } = useI18n()

const rows = [
  { kind: 'host', items: INSTITUTIONS.slice(0, 1) },
  { kind: 'academic', items: INSTITUTIONS.slice(1, 8) },
  { kind: 'academic', items: INSTITUTIONS.slice(8, 14) },
  { kind: 'industry', items: INSTITUTIONS.slice(14, 20) },
  { kind: 'industry', items: INSTITUTIONS.slice(20, 25) },
]
</script>

<template>
  <section id="community" class="section">
    <div class="shell">
      <SectionHead :num="COMMUNITY.num" :label="COMMUNITY.label" :title="COMMUNITY.title" :lead="COMMUNITY.lead" />

      <div class="wall">
        <ul v-for="(row, ri) in rows" :key="ri" class="wall__row" :class="`wall__row--${row.kind}`" :style="{ '--cols': row.items.length }">
          <li v-for="inst in row.items" :key="inst.name.en" class="wall__item">
            <component :is="inst.href ? 'a' : 'div'" class="wall__link" :href="inst.href || undefined"
              :target="inst.href ? '_blank' : undefined" :rel="inst.href ? 'noopener noreferrer' : undefined">
              <span class="wall__logo"><img :src="inst.logo" :alt="inst.name.en" loading="lazy" decoding="async" /></span>
              <span class="wall__name">{{ t(inst.name) }}</span>
            </component>
          </li>
        </ul>
      </div>

      <p class="wall__note">
        {{ t({ en: 'Institutions are grouped as host, academic partners and industry partners.', zh: '机构按主办方、学术合作方与产业合作方分组列出。' }) }}
      </p>
    </div>
  </section>
</template>

<style scoped>
.wall { display: flex; flex-direction: column; gap: clamp(1.5rem, 1.2rem + 1.2vw, 2.4rem); }
.wall__row { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(var(--cols), minmax(0, 1fr)); align-items: start; gap: clamp(1rem, 0.8rem + 1vw, 2rem); }
.wall__row--host { grid-template-columns: minmax(0, 1fr); max-width: 22rem; margin: 0 auto; padding-bottom: clamp(1.1rem, 0.9rem + 0.8vw, 1.6rem); border-bottom: 1px solid var(--line); }
.wall__row--host + .wall__row { margin-top: 0.3rem; }
.wall__row--academic + .wall__row--industry { margin-top: 0.45rem; padding-top: clamp(1.3rem, 1rem + 1vw, 2rem); border-top: 1px solid var(--line); }
.wall__item { min-width: 0; }
.wall__link { display: flex; flex-direction: column; align-items: center; gap: 0.6rem; text-decoration: none; }
.wall__link:hover { text-decoration: none; }
.wall__logo { display: grid; place-items: center; height: 3.2rem; width: 100%; }
.wall__logo img { max-height: 2.8rem; max-width: 9rem; width: auto; height: auto; opacity: 0.86; transition: opacity var(--dur-2) var(--ease), transform var(--dur-2) var(--ease); }
.wall__link:hover .wall__logo img { opacity: 1; transform: translateY(-2px); }
.wall__row--host .wall__logo { height: 4.1rem; }
.wall__row--host .wall__logo img { max-height: 3.4rem; max-width: 12rem; }
.wall__row--host .wall__name { display: block; font-size: 0.72rem; color: var(--ink-soft); }
.wall__row--academic .wall__logo { height: 6.2rem; }
.wall__row--academic .wall__logo img { max-height: 5.6rem; max-width: 13rem; }
.wall__row--industry .wall__logo { height: 2.9rem; }
.wall__row--industry .wall__logo img { max-height: 2.5rem; max-width: 7.8rem; }
.wall__name { font-size: 0.625rem; line-height: 1.35; color: var(--ink-mute); text-align: center; max-width: 11rem; }
.wall__link:hover .wall__name { color: var(--ink-soft); }
.wall__note { max-width: 78ch; margin: 1.8rem auto 0; font-size: var(--fs-tick); line-height: 1.6; color: var(--ink-mute); text-align: center; }

@media (max-width: 760px) {
  .wall { gap: 1.5rem; }
  .wall__row { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.3rem 0.8rem; }
  .wall__row--host { grid-template-columns: minmax(0, 1fr); max-width: 15rem; }
  .wall__logo { height: 2.7rem; }
  .wall__logo img { max-height: 2.4rem; max-width: 100%; }
  .wall__row--host .wall__logo { height: 4rem; }
  .wall__row--host .wall__logo img { max-height: 3.5rem; max-width: 100%; }
  .wall__row--academic .wall__logo { height: 4.6rem; }
  .wall__row--academic .wall__logo img { max-height: 4.1rem; max-width: 100%; }
  .wall__row--industry .wall__logo { height: 2.5rem; }
  .wall__row--industry .wall__logo img { max-height: 2.2rem; max-width: 100%; }
  .wall__name { font-size: 0.58rem; max-width: 8.4rem; }
  .wall__note { text-align: left; }
}
@media (max-width: 520px) {
  .wall__row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
