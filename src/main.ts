import { createApp } from 'vue'
import App from './App.vue'
import './styles/tokens.css'
import './styles/base.css'
import './styles/robocoin.css'
import { initTheme } from './composables/useTheme'
import { vReveal } from './composables/useReveal'

initTheme()
createApp(App).directive('reveal', vReveal).mount('#app')
