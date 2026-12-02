<script setup lang="ts">
import { USAGE_BRANCHES } from '@/data/usage'
import { useI18n } from '@/composables/useI18n'

const { t } = useI18n()

// VLA and WAM hold one branch each; the third column stacks world models and
// benchmarks, which are the two shortest lists.
const columns = [[USAGE_BRANCHES[0]], [USAGE_BRANCHES[1]], USAGE_BRANCHES.slice(2)]
</script>

<template>
  <div class="ubranches">
    <div v-for="(column, ci) in columns" :key="ci" class="ubranches__col">
      <section v-for="branch in column" :key="branch.key" class="ubranch">
        <h3 class="ubranch__title">{{ t(branch.label) }}</h3>
        <ul class="ubranch__list">
          <li v-for="item in branch.items" :key="item.work">
            <component
              :is="item.href ? 'a' : 'div'"
              class="uwork"
              :href="item.href"
              :target="item.href ? '_blank' : undefined"
              :rel="item.href ? 'noopener noreferrer' : undefined"
            >
              <span class="uwork__logo" aria-hidden="true">
                <img :src="item.logo" :alt="item.work" loading="lazy" decoding="async" />
              </span>
              <span class="uwork__copy">
                <span class="uwork__name">{{ item.work }}</span>
                <span class="uwork__org">{{ item.org }}</span>
              </span>
            </component>
          </li>
        </ul>
      </section>
    </div>
  </div>
</template>

<style scoped>
.ubranches {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
}

.ubranches__col {
  display: flex;
  flex-direction: column;
  min-width: 0;
  padding-right: 1.3rem;
}

.ubranches__col + .ubranches__col {
  padding-left: 1.3rem;
  border-left: 1px solid var(--line);
}

.ubranches__col:last-child {
  padding-right: 0;
}

.ubranch {
  display: flex;
  flex: 1 0 auto;
  flex-direction: column;
}

.ubranch + .ubranch {
  margin-top: 1.5rem;
}

.ubranch__title {
  margin: 0 0 0.3rem;
  padding-bottom: 0.4rem;
  border-bottom: 1px solid var(--line-strong);
  font-family: var(--ff-mono);
  font-size: var(--fs-tick);
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ink);
}

.ubranch__list {
  display: flex;
  flex: 1 0 auto;
  flex-direction: column;
  list-style: none;
  margin: 0;
  padding: 0;
}

.ubranch__list > li {
  display: flex;
  flex: 1 0 auto;
}

.uwork {
  display: grid;
  flex: 1;
  height: 100%;
  grid-template-columns: 42px minmax(0, 1fr);
  gap: 0.6rem;
  align-items: center;
  min-height: 2.55rem;
  padding: 0.35rem 0;
  border-bottom: 1px solid var(--line);
  text-decoration: none;
  color: inherit;
}

.uwork:hover {
  text-decoration: none;
}

.uwork__logo {
  display: grid;
  place-items: center;
  height: 22px;
}

.uwork__logo img {
  max-width: 40px;
  max-height: 20px;
  width: auto;
  height: auto;
  object-fit: contain;
}

/* Wide wordmarks are pulled back to the square marks' 20 px box so the logo
   column reads as one aligned run rather than three oversized flags. */
.uwork__logo img[src$='x-square.png'],
.uwork__logo img[src$='nvidia.svg'],
.uwork__logo img[src$='sensetime.png'] {
  max-width: 20px;
}

.uwork__copy {
  display: flex;
  flex-direction: column;
  gap: 0.05rem;
  min-width: 0;
}

.uwork__name {
  font-size: var(--fs-micro);
  line-height: 1.3;
  letter-spacing: -0.01em;
  color: var(--ink);
}

.uwork:hover .uwork__name {
  text-decoration: underline;
  text-underline-offset: 0.17em;
  text-decoration-thickness: 1px;
}

.uwork__org {
  font-family: var(--ff-mono);
  font-size: var(--fs-tick);
  line-height: 1.4;
  color: var(--ink-mute);
}

@media (max-width: 900px) {
  .ubranches {
    grid-template-columns: minmax(0, 1fr);
  }

  .ubranches__col,
  .ubranches__col + .ubranches__col {
    padding: 0 0 1.1rem;
    border-left: 0;
  }

  .ubranches__col + .ubranches__col {
    padding-top: 1.1rem;
    border-top: 1px solid var(--line);
  }

  .ubranch + .ubranch {
    margin-top: 1.2rem;
  }
}

@media (max-width: 640px) {
  .uwork {
    grid-template-columns: 38px minmax(0, 1fr);
    gap: 0.55rem;
  }
}
</style>
