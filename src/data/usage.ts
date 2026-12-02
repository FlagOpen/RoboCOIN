import type { Bi } from '@/content'

export interface UsageWork {
  work: string
  org: string
  logo: string
  mark: string
  href?: string
}

export interface UsageBranch {
  key: 'vla' | 'wam' | 'wm' | 'benchmark'
  label: Bi
  items: UsageWork[]
}

/**
 * Selected research use of RoboCOIN: 23 works out of the 82 entries in the
 * AhaData Group usage ledger, grouped by model direction. Logos keep their
 * brand colours; the monogram is the fallback when a mark is missing.
 */
export const USAGE_BRANCHES: UsageBranch[] = [
  {
    key: 'vla',
    label: { en: 'VLA', zh: 'VLA' },
    items: [
      { work: 'Qwen-RobotManip', org: 'Qwen Team, Alibaba', logo: 'logos/works/qwen.svg', mark: 'QW' },
      { work: 'H-VLA', org: 'Samsung', logo: 'logos/works/samsung.png', mark: 'SS' },
      { work: 'CHAMP', org: 'D-Robotics · CASIA', logo: 'logos/works/d-robotics.png', mark: 'DR' },
      { work: 'One Policy, Many Embodiments', org: 'Xiaomi · University of Macau', logo: 'logos/works/xiaomi.svg', mark: 'MI' },
      { work: 'JoyAI-RA 0.5', org: 'JD · Joy Future Academy', logo: 'logos/works/jd.png', mark: 'JD' },
      { work: 'Wall-OSS-0.5', org: 'X Square Robot', logo: 'logos/works/x-square.png', mark: 'XS' },
      { work: 'RoboAtom', org: 'Shanghai AI Lab', logo: 'logos/works/shanghai-ai-lab-square.png', mark: 'SAIL' },
      { work: 'NAT', org: 'UT Dallas · Stanford', logo: 'logos/works/stanford.png', mark: 'SU' },
    ],
  },
  {
    key: 'wam',
    label: { en: 'WAM', zh: 'WAM' },
    items: [
      { work: 'ABot-M0.5', org: 'AMAP CV Lab, Alibaba', logo: 'logos/works/alibaba.png', mark: 'AL' },
      { work: 'LDA-1B', org: 'Galbot · Peking University', logo: 'logos/works/galbot.png', mark: 'G' },
      { work: 'AHA-WAM', org: 'SJTU · Baidu · Shanghai AI Lab', logo: 'logos/works/baidu.svg', mark: 'BD' },
      { work: 'OpenWAM', org: 'Stanford University', logo: 'logos/works/stanford.png', mark: 'SU' },
      { work: 'ABot-PhysWorld', org: 'AMAP CV Lab, Alibaba', logo: 'logos/works/alibaba.png', mark: 'AL' },
      { work: 'Video Prediction Policy 2', org: 'UC Berkeley', logo: 'logos/works/berkeley.png', mark: 'UCB' },
      { work: 'RxBrain', org: 'Tencent Robotics X · Hunyuan', logo: 'logos/works/tencent.png', mark: 'TX' },
      { work: 'ThinkWorld', org: 'NVIDIA · KAIST', logo: 'logos/works/nvidia.svg', mark: 'NV', href: 'https://thinkworld-project.github.io/' },
    ],
  },
  {
    key: 'wm',
    label: { en: 'World models', zh: '世界模型' },
    items: [
      { work: 'Causal World Modeling', org: 'Robbyant · Ant Group', logo: 'logos/works/ant.png', mark: 'AN' },
      { work: 'ViewDreamer', org: 'Meta AI · Imperial College', logo: 'logos/works/meta.svg', mark: 'ME' },
      { work: 'ProWorld', org: 'Meituan · Sun Yat-sen', logo: 'logos/works/meituan.svg', mark: 'MT' },
      { work: 'World Value Models', org: 'ByteDance Seed · PKU · Tsinghua', logo: 'logos/works/bytedance.svg', mark: 'BD' },
      { work: 'World Models as Native LAM', org: 'SenseTime · NTU · ACE Robotics', logo: 'logos/works/sensetime.png', mark: 'ST' },
    ],
  },
  {
    key: 'benchmark',
    label: { en: 'Benchmarks', zh: '评测基准' },
    items: [
      { work: 'LARY', org: 'Meituan', logo: 'logos/works/meituan.svg', mark: 'MT' },
      { work: 'VERDI', org: 'Tsinghua · BAAI · Macau', logo: 'logos/works/tsinghua.svg', mark: 'TH' },
    ],
  },
]
