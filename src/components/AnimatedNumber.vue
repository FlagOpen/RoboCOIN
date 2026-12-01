<script setup lang="ts">
import { computed, watch } from 'vue'
import { useCountUp, useInView } from '@/composables/useReveal'

const props = defineProps<{ value: string }>()

const target = Number(props.value.replace(/,/g, ''))
const numeric = Number.isFinite(target)
const { el, shown } = useInView<HTMLSpanElement>({ margin: '0px 0px -6% 0px' })
const { text, run } = useCountUp(target, { duration: 1300 })

watch(shown, (on) => { if (on && numeric) run() }, { immediate: true })

const display = computed(() => (numeric ? text.value : props.value))
</script>

<template>
  <span ref="el" class="num">{{ display }}</span>
</template>

<style scoped>
.num { font-variant-numeric: tabular-nums; }
</style>
