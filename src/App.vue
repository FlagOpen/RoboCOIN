<script setup lang="ts">
import { onMounted } from 'vue'
import SiteNav from '@/components/SiteNav.vue'
import SiteToc from '@/components/SiteToc.vue'
import SiteNotes from '@/components/SiteNotes.vue'
import QrCorner from '@/components/QrCorner.vue'
import HeroSection from '@/sections/HeroSection.vue'
import DistributionSection from '@/sections/DistributionSection.vue'
import PyramidSection from '@/sections/PyramidSection.vue'
import ComparisonSection from '@/sections/ComparisonSection.vue'
import FrameworkSection from '@/sections/FrameworkSection.vue'
import CommunitySection from '@/sections/CommunitySection.vue'
import UsageSection from '@/sections/UsageSection.vue'
import ReleaseSection from '@/sections/ReleaseSection.vue'
import AbstractSection from '@/sections/AbstractSection.vue'
import MotivationSection from '@/sections/MotivationSection.vue'
import SiteFooter from '@/sections/SiteFooter.vue'
import { UI } from '@/content'
import { useI18n } from '@/composables/useI18n'
import { initSeo } from '@/composables/useSeo'

const { t } = useI18n()
initSeo()

onMounted(async () => {
  if (!location.hash) return
  try { await document.fonts.ready } catch { /* fonts API unavailable */ }
  requestAnimationFrame(() => document.getElementById(location.hash.slice(1))?.scrollIntoView())
})
</script>

<template>
  <a class="skip-link" href="#main">{{ t(UI.skip) }}</a>
  <SiteNav />
  <SiteToc />
  <SiteNotes />
  <QrCorner />

  <main id="main">
    <HeroSection />
    <AbstractSection />
    <MotivationSection />
    <DistributionSection />
    <PyramidSection />
    <ComparisonSection />
    <FrameworkSection />
    <CommunitySection />
    <UsageSection />
    <ReleaseSection />
  </main>

  <SiteFooter />
</template>
