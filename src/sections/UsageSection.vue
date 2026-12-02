<script setup lang="ts">
import { useI18n } from '@/composables/useI18n'
import { USAGE } from '@/content'
import SectionHead from '@/components/SectionHead.vue'
import DownloadCurve from '@/components/DownloadCurve.vue'
import TopDatasets from '@/components/TopDatasets.vue'
import UsageMap from '@/components/UsageMap.vue'
import UsageBranches from '@/components/UsageBranches.vue'
import snapshotJson from '@/data/downloads.json'

const { t } = useI18n()
const updated = (snapshotJson as unknown as { asOf: string }).asOf
</script>

<template>
  <section id="usage" class="section">
    <div class="shell">
      <SectionHead :num="USAGE.num" :label="USAGE.label" :title="USAGE.title" :lead="USAGE.lead">
        <p class="usage__stamp">{{ t({ en: 'data as of', zh: '数据截至' }) }} {{ updated }}</p>
      </SectionHead>

      <div class="usage__body">
        <div class="usage__grid">
          <DownloadCurve />
          <TopDatasets />
          <UsageMap />
        </div>

        <div class="usage__lists">
          <header class="usage__subhead">
            <p class="usage__sub-label">{{ t({ en: 'Documented research use', zh: '论文中的使用' }) }}</p>
            <p class="usage__sub-note">{{ t({ en: 'selected from 82 works that directly use the data', zh: '选自 82 项直接使用本数据的工作' }) }}</p>
          </header>
          <UsageBranches />
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.usage__stamp {
  margin: 0.7rem 0 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-mute);
}

.usage__grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 2fr);
  align-items: stretch;
}

.usage__grid > :not(:last-child) {
  padding-right: clamp(0.9rem, 0.7rem + 0.8vw, 1.4rem);
}

.usage__grid > :not(:first-child) {
  padding-left: clamp(0.9rem, 0.7rem + 0.8vw, 1.4rem);
  border-left: 1px solid var(--line);
}

.usage__lists {
  margin-top: clamp(1.6rem, 1.3rem + 1vw, 2.2rem);
  padding-top: clamp(1rem, 0.85rem + 0.6vw, 1.4rem);
  border-top: 1px solid var(--line-strong);
}

.usage__subhead {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.3rem 1rem;
  margin-bottom: 0.9rem;
}

.usage__sub-label {
  margin: 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-tick);
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink);
}

.usage__sub-note {
  margin: 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.03em;
  color: var(--ink-mute);
}

@media (max-width: 900px) {
  .usage__grid {
    grid-template-columns: minmax(0, 1fr);
  }

  .usage__grid > :not(:last-child) {
    padding-right: 0;
  }

  .usage__grid > :not(:first-child) {
    margin-top: 1.3rem;
    padding-top: 1.3rem;
    padding-left: 0;
    border-top: 1px solid var(--line);
    border-left: 0;
  }
}

/* Brand marks and the charts sit on a paper plate in the dark theme, like the
   institution wall and the other dense figures. */
:global(html[data-theme='dark'] .usage__body) {
  --paper: #ffffff;
  --line: #e9eff5;
  --line-strong: #cad8e3;
  --ink: #14202b;
  --ink-body: #2b3a47;
  --ink-soft: #55666f;
  --ink-mute: #6d7f8c;
  --c-blue: #1f5f96;
  --c-teal: #0f6f68;
  --c-accent: #a2552c;
  --t-blue: #dfeaf6;
  padding: clamp(1.1rem, 1rem + 0.8vw, 1.6rem);
  border-radius: 14px;
  background: #ffffff;
  color-scheme: light;
}
</style>
