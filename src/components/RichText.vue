<script setup lang="ts">
import { computed } from 'vue'

/**
 * A very small inline formatter for trusted copy.
 * Supports **strong**, <strong>…</strong> and <em>…</em> without v-html.
 */
const props = defineProps<{ text: string }>()

type Part = { text: string; kind: 'text' | 'strong' | 'em' }
const parts = computed<Part[]>(() => {
  const out: Part[] = []
  const re = /(\*\*.+?\*\*|<strong>.+?<\/strong>|<em>.+?<\/em>)/g
  let last = 0
  for (const m of props.text.matchAll(re)) {
    const at = m.index ?? 0
    if (at > last) out.push({ text: props.text.slice(last, at), kind: 'text' })
    const token = m[0]
    if (token.startsWith('**')) out.push({ text: token.slice(2, -2), kind: 'strong' })
    else if (token.startsWith('<strong>')) out.push({ text: token.slice(8, -9), kind: 'strong' })
    else out.push({ text: token.slice(4, -5), kind: 'em' })
    last = at + token.length
  }
  if (last < props.text.length) out.push({ text: props.text.slice(last), kind: 'text' })
  return out
})
</script>

<template>
  <template v-for="(part, i) in parts" :key="i">
    <strong v-if="part.kind === 'strong'">{{ part.text }}</strong>
    <em v-else-if="part.kind === 'em'">{{ part.text }}</em>
    <template v-else>{{ part.text }}</template>
  </template>
</template>
