<script setup lang="ts">
defineProps<{ label: string; note?: string }>()
</script>

<template>
  <header class="phead">
    <p class="phead__label">{{ label }}</p>
    <p v-if="note" class="phead__note">{{ note }}</p>
  </header>
</template>

<style scoped>
.phead {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.4rem 0.6rem;
  padding-bottom: 0.4rem;
  border-bottom: 1px solid var(--line);
}

.phead__label {
  margin: 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-tick);
  font-weight: 500;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--ink);
  white-space: nowrap;
}

.phead__note {
  margin: 0;
  font-family: var(--ff-mono);
  font-size: var(--fs-mark);
  letter-spacing: 0.02em;
  color: var(--ink-mute);
  white-space: nowrap;
}
</style>
