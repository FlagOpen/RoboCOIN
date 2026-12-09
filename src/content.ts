/**
 * Bilingual copy and data for the RoboCOIN release page.
 * English is primary; Chinese is a parallel translation. Numbers, platform
 * names and annotation fields come from the published RoboCOIN release.
 */

export type L = 'en' | 'zh'
export type Bi = Record<L, string>

const b = (en: string, zh: string): Bi => ({ en, zh })

export const SITE = {
  name: 'RoboCOIN',
  short: 'RoboCOIN',
  team: 'BAAI · AhaData Group',
  date: b('November 2025', '2025 年 11 月'),
} as const

export const LINKS = {
  report: 'https://arxiv.org/abs/2511.17441',
  github: 'https://github.com/FlagOpen/RoboCOIN',
  data: 'https://flagopen.github.io/RoboCOIN-DataManager/',
  baai: 'https://www.baai.ac.cn/',
} as const

export const UI = {
  contents: b('Contents', '目录'),
  notes: b('Notes', '注释'),
  notesAria: b('Margin notes for this section', '本节的边注'),
  toTop: b('Back to top', '回到顶部'),
  languageToggle: b('中文', 'EN'),
  languageToggleAria: b('Switch language', '切换语言'),
  moreResearch: b('More research', '更多研究'),
  groupMenu: b('BAAI-AhaData Group releases', 'BAAI-AhaData Group 系列'),
  groupName: b('BAAI-AhaData Group', 'BAAI-AhaData Group'),
  groupTag: b('Team', '团队'),
  skip: b('Skip to content', '跳到正文'),
  readRelease: b('Read the release', '阅读全文'),
  fig: b('Figure', '图'),
  play: b('Play', '播放'),
  pause: b('Pause', '暂停'),
  previous: b('Previous', '上一帧'),
  next: b('Next', '下一帧'),
  fullscreen: b('Fullscreen', '全屏'),
  mute: b('Mute', '静音'),
  unmute: b('Unmute', '取消静音'),
} as const

export interface NavChild { id: string; label: Bi }
export interface NavItem { id: string; num?: string; label: Bi; children?: NavChild[] }

export const NAV: NavItem[] = [
  { id: 'abstract', label: b('Abstract', '摘要') },
  { id: 'motivation', num: '01', label: b('Evolution', '数据演进') },
  {
    id: 'distribution', num: '02', label: b('Data distribution', '数据分布'),
    children: [
      { id: 'distribution-robots', label: b('Robot distribution', '机器人分布') },
      { id: 'distribution-scenes', label: b('Scene distribution', '场景分布') },
      { id: 'task-taxonomy', label: b('Task taxonomy', '任务分类') },
    ],
  },
  { id: 'pyramid', num: '03', label: b('Hierarchical annotation', '分层标注') },
  { id: 'comparison', num: '04', label: b('Comparison', '对比') },
  { id: 'framework', num: '05', label: b('CoRobot framework', 'CoRobot 框架') },
  { id: 'community', num: '06', label: b('Contributors', '共建机构') },
  { id: 'usage', num: '07', label: b('Usage', '使用') },
  { id: 'release', num: '08', label: b('Release & cite', '发布与引用') },
]

export interface Note { term: Bi; gloss: Bi }
export const NOTES: Record<string, Note[]> = {
  abstract: [
    { term: b('Multi-embodiment', '多本体'), gloss: b('One dataset assembled from several different robot bodies, not one rig repeated many times.', '由多种不同机器人本体组成的数据集，而不是同一套设备重复采集。') },
    { term: b('Hierarchical annotation', '分层标注'), gloss: b('The same episode described at three altitudes: what the task is, what each segment does, and what each frame’s motion is.', '同一条片段在三个高度上的描述：任务是什么、每一段做什么、每一帧的运动是什么。') },
    { term: b('RTML', 'RTML'), gloss: b('Robot Trajectory Markup Language — the schema CoRobot uses to check, annotate and exchange a trajectory.', '机器人轨迹标记语言：CoRobot 用来校验、标注与交换轨迹的格式。') },
  ],
  motivation: [
    { term: b('Heterogeneity', '异构性'), gloss: b('Different arms, grippers, cameras, control rates and file formats — the reason pooling robot data is hard.', '不同的机械臂、夹爪、相机、控制频率与文件格式，也是机器人数据难以汇聚的原因。') },
    { term: b('Schema', '数据模式'), gloss: b('The shared set of names and units that lets two platforms’ trajectories sit in the same table.', '一套共享的字段名与单位，让两个平台的轨迹能放进同一张表。') },
  ],
  distribution: [
    { term: b('Coordination', '协调性'), gloss: b('How much the two arms must work together: low for one hand holding while the other acts, high for a joint manipulation.', '两条臂需要多紧密地配合：单手扶住、另一手操作属于低协调，共同完成一次操作属于高协调。') },
    { term: b('Object variability', '物体可变性'), gloss: b('Rigid, hinged or deformable — the property that most changes how a grasp has to be planned.', '刚性、铰链或可变形，这一属性最影响抓取如何规划。') },
    { term: b('Action verb', '动作词'), gloss: b('The 36 verb classes used to tag what a hand does in a segment: grasp, pick, place, fold, pour, and so on.', '用于标注片段中手部动作的 36 个动词类别：抓、取、放、折、倒等。') },
  ],
  taxonomy: [
    { term: b('Subtask', '子任务'), gloss: b('A segment of a trajectory that has one intent, such as “right gripper lift basket”.', '轨迹中具有单一意图的一段，例如“右夹爪抬起篮子”。') },
    { term: b('Hinged object', '铰链物体'), gloss: b('An object whose usable motion is a rotation: a door, a lid, a drawer.', '可用运动为旋转的物体：门、盖子、抽屉。') },
  ],
  pyramid: [
    { term: b('Trajectory level', '轨迹级'), gloss: b('A natural-language description of the whole episode: scene, objects and their arrangement.', '对整条片段的自然语言描述：场景、物体及其摆放。') },
    { term: b('Segment level', '片段级'), gloss: b('A short subtask label for a span of frames, written from the operator’s intent.', '针对一段帧的短子任务标签，按操作者意图书写。') },
    { term: b('Frame level', '帧级'), gloss: b('Per-frame kinematics for each arm: direction, speed, acceleration and gripper state.', '每帧每条臂的运动学：方向、速度、加速度与夹爪状态。') },
  ],
  comparison: [
    { term: b('Flat annotation', '扁平标注'), gloss: b('One label per trajectory, without a segment or frame hierarchy underneath.', '每条轨迹只有一个标签，下面没有分段或帧级层级。') },
  ],
  framework: [
    { term: b('DataForge', 'DataForge'), gloss: b('The quality and annotation module: it finds stutter, static frames and timestamp misalignment, then proposes scene, task and description labels.', '质量与标注模块：检测卡顿、静止帧与时间戳错位，并生成场景、任务与描述标签。') },
    { term: b('DataManager', 'DataManager'), gloss: b('Atomic storage and retrieval: search, visualize, extract and download individual trajectories.', '原子化存储与检索：搜索、可视化、抽取与下载单条轨迹。') },
  ],
  community: [
    { term: b('Collaborator', '合作机构'), gloss: b('A company or university that contributed platforms, operators, scenes or annotation effort to the corpus.', '为语料库提供平台、操作员、场景或标注工作的公司或高校。') },
    { term: b('Host', '主办机构'), gloss: b('BAAI coordinates the release and hosts the dataset, the toolchain and their documentation.', '智源研究院协调本次发布，并托管数据集、工具链及其文档。') },
  ],
  usage: [
    { term: b('VLA', 'VLA'), gloss: b('Vision-language-action policies: models that map an instruction and a camera view to motor commands, pre-trained or fine-tuned on this corpus.', '视觉-语言-动作策略：把指令与相机画面映射为电机指令的模型，在本语料库上做预训练或微调。') },
    { term: b('WAM', 'WAM'), gloss: b('World-action models: they learn how an action changes the scene, then use that prediction to act.', '世界动作模型：学习动作如何改变场景，并用这一预测来行动。') },
    { term: b('Benchmark', '评测基准'), gloss: b('An evaluation suite that scores a policy on held-out manipulation tasks from the corpus.', '用语料库中留出的操作任务对策略打分的评测套件。') },
  ],
  release: [
    { term: b('Open source', '开源'), gloss: b('The dataset, schema and tooling are released for research use; the repository carries the current access terms.', '数据集、模式与工具面向研究用途发布；当前访问条款见代码仓库。') },
    { term: b('Data manager', '数据管理'), gloss: b('A browser tool for inspecting, filtering and extracting single trajectories before a bulk download.', '在批量下载前查看、筛选与抽取单条轨迹的浏览器工具。') },
  ],
}

/* ------------------------------------------------------------------ cover */

export const COVER = {
  eyebrow: b('BAAI · AhaData Group · Multi-embodiment bimanual data', 'BAAI · AhaData Group · 多本体双臂数据'),
  title: b(
    'RoboCOIN: An Open-Sourced Bimanual Robotic Data Collection for Integrated Manipulation',
    'RoboCOIN：面向集成操作的开源双臂机器人数据采集',
  ),
  tldr: b(
    '180,000+ real-world bimanual demonstrations from 15 robot platforms — one corpus, three annotation levels, and a toolchain that makes them comparable.',
    '来自 15 个机器人平台的 18 万+ 次真实双臂演示：一个语料库、三层标注，以及让它们彼此可比的一套工具链。',
  ),
  metrics: [
    { value: '180K', unit: '+', label: b('Recorded trajectories', '已记录轨迹'), sub: b('real-world human teleoperation', '真实世界人工遥操作') },
    { value: '15', unit: '', label: b('Robot embodiments', '机器人本体'), sub: b('three form factors', '三种形态') },
    { value: '16', unit: '', label: b('Scenarios', '场景'), sub: b('residential · commercial · working', '住宅 · 商业 · 工作') },
    { value: '421', unit: '', label: b('Tasks', '任务'), sub: b('one coordination grid', '同一套协调性网格') },
  ],
  actions: [
    { id: 'download', label: b('Seek & Download', '获取与下载'), href: LINKS.data, primary: true, icon: 'data' },
    { id: 'report', label: b('Technical Report', '技术报告'), href: LINKS.report, primary: false, icon: 'report' },
    { id: 'github', label: b('GitHub', 'GitHub'), href: LINKS.github, primary: false, icon: 'github' },
  ],
} as const

/* --------------------------------------------------------------- abstract */

export const ABSTRACT = {
  num: '00',
  title: b('Abstract', '摘要'),
  body: [
    b(
      'Bimanual manipulation is the step after single-arm pick-and-place: two hands have to agree on a grasp, a transfer and a release, often while one of them holds the world still. The data needed to learn that agreement exists, but it is scattered across laboratories, robot models, grippers, cameras and file formats. Scale alone does not make it one corpus.',
      '双臂操作是单臂抓放之后的下一步：两只手必须就抓取、转移与释放达成一致，而且常常是一只手把世界固定住。学习这种协同所需的数据已经存在，却散落在不同的实验室、机器人型号、夹爪、相机与文件格式之间。仅有规模，并不能让它们成为一个语料库。',
    ),
    b(
      'RoboCOIN collects <strong>180,000+ demonstrations</strong> from <strong>15 robotic platforms</strong> across <strong>16 scenarios</strong> and <strong>421 tasks</strong>. Tasks are organised twice — by bimanual coordination and by object variability — so a trajectory can be compared with another platform’s trajectory that solves the same kind of problem. Every episode is described by a <strong>hierarchical capability pyramid</strong>: trajectory-level language, segment-level subtasks, and frame-level kinematics.',
      'RoboCOIN 汇集了来自 <strong>15 个机器人平台</strong>、覆盖 <strong>16 个场景</strong>与 <strong>421 项任务</strong>的 <strong>18 万+ 次演示</strong>。任务按两种维度组织：双臂协调性与物体可变性，因此一条轨迹可以与另一平台解决同类问题的轨迹相比较。每条片段都由<strong>分层能力金字塔</strong>描述：轨迹级语言、片段级子任务与帧级运动学。',
    ),
    b(
      'The release ships with <strong>CoRobot</strong>, a processing framework built around <strong>RTML</strong> (Robot Trajectory Markup Language) for quality assessment, automatic annotation and unified multi-embodiment management. The data, the schema and the tools are released together, so a new platform can be added without inventing a new pipeline.',
      '本次发布同时提供 <strong>CoRobot</strong>：一个围绕 <strong>RTML</strong>（机器人轨迹标记语言）构建的处理框架，用于质量评估、自动标注与统一的多本体管理。数据、模式与工具一起发布，新平台加入时不必再另造一条流水线。',
    ),
  ],
} as const

/* -------------------------------------------------------------- motivation */

export const MOTIVATION = {
  num: '01',
  label: b('Evolution', '数据演进'),
  title: b(
    'Each generation added an axis. RoboCOIN adds the last.',
    '每一代都补上一个维度；RoboCOIN 补上最后一个。',
  ),
  lead: b(
    'Robot data has moved through three generations: small single-lab sets, pooled single-arm collections, and bimanual data on one body. Each added scale or arms; none made bimanual behaviour comparable across bodies. RoboCOIN adds the missing axes.',
    '机器人数据经历了三代：单实验室小数据、汇聚式单臂集合、单本体双臂数据。每一代都增加了规模或手臂，却没有让不同本体上的双臂行为可比。RoboCOIN 补上缺失的维度。',
  ),
  figure: {
    num: '01',
    title: b('Four generations. One missing axis.', '四代数据，一个缺失的维度。'),
    tags: b('arms · bodies · labels · comparability', '手臂 · 本体 · 标签 · 可比性'),
    steps: [
      {
        n: '01',
        label: b('Early small data', '早期小数据'),
        axis: b('One arm · one lab', '一条手臂 · 一个实验室'),
        note: b('A few tasks, flat labels, little portability.', '少量任务、扁平标签，几乎没有可迁移性。'),
        tags: [b('single-arm', '单臂'), b('flat labels', '扁平标签')],
      },
      {
        n: '02',
        label: b('Large single-arm collections', '大量单臂集合'),
        axis: b('One arm · pooled', '一条手臂 · 汇聚'),
        note: b('Open X-Embodiment, DROID, BridgeData V2.', 'Open X-Embodiment、DROID、BridgeData V2。'),
        tags: [b('scale', '规模'), b('single-arm', '单臂'), b('flat labels', '扁平标签')],
      },
      {
        n: '03',
        label: b('Bimanual, one body', '双臂，单本体'),
        axis: b('Two arms · one body', '两条手臂 · 一个本体'),
        note: b('AgiBot World, Open Galaxea: two arms, one platform.', 'AgiBot World、Open Galaxea：两条手臂，一个平台。'),
        tags: [b('bimanual', '双臂'), b('one body', '单本体'), b('flat labels', '扁平标签')],
      },
      {
        n: '04',
        label: b('RoboCOIN', 'RoboCOIN'),
        axis: b('Two arms · 15 bodies', '两条手臂 · 15 种本体'),
        note: b('One RTML schema, three annotation levels, comparable across bodies.', '一套 RTML 模式、三层标注，可跨本体比较。'),
        tags: [b('15 bodies', '15 种本体'), b('3 levels', '三层标注'), b('comparable', '可比较')],
        now: true,
      },
    ],
  },
} as const

/* ------------------------------------------------------------ distribution */

export const DISTRIBUTION = {
  num: '02',
  label: b('Data distribution', '数据分布'),
  title: b('Breadth in bodies, depth in labels.', '本体的广度，标注的深度。'),
  lead: b(
    'The corpus can be read three ways: by who recorded it, by where it was recorded, and by what the hands actually did. The first sets the embodiment mix; the second sets the scene vocabulary; the third sets the action and object vocabulary that the annotations use.',
    '这个语料库可以从三个方向阅读：谁录的、在哪里录的、双手实际做了什么。第一个方向给出本体构成；第二个给出场景词表；第三个给出标注所使用的动作与物体词表。',
  ),
  stats: [
    { value: '183,412', label: b('Recorded trajectories', '已录轨迹'), sub: b('summed over 15 platforms', '15 个平台合计') },
    { value: '16', label: b('Scenarios', '场景'), sub: b('residential · commercial · working', '住宅 · 商业 · 工作') },
    { value: '36', label: b('Action verbs', '动作动词'), sub: b('low + high coordination', '低协调 + 高协调') },
    { value: '432', label: b('Object classes', '物体类别'), sub: b('rigid · hinged · deformable', '刚性 · 铰链 · 可变形') },
  ],
  figure: {
    num: '02',
    title: b('The corpus at a glance', '语料库一览'),
    tags: b('EMBODIMENT · SCENES', '本体 · 场景'),
  },
} as const

export interface Platform {
  id: string
  name: string
  maker: string
  group: 'dual' | 'half' | 'humanoid'
  image: string
  traj: number
  dexterous?: boolean
  note: Bi
}

export const PLATFORM_GROUPS = [
  {
    id: 'dual' as const,
    label: b('Dual-arm', '双臂'),
    class: 'dual',
    blurb: b('Two arms on a fixed or mobile base; the corpus starts here.', '固定或移动底座上的两条机械臂；语料库从这里开始。'),
  },
  {
    id: 'half' as const,
    label: b('Semi-humanoid', '半人形'),
    class: 'half',
    blurb: b('A torso, a head and two arms on a mobile base.', '移动底座上的躯干、头部与两条机械臂。'),
  },
  {
    id: 'humanoid' as const,
    label: b('Humanoid', '人形'),
    class: 'humanoid',
    blurb: b('Two arms with dexterous hands, on a legged or wheeled body.', '带灵巧双手的两条机械臂，安装在足式或轮式身体上。'),
  },
] as const

export const PLATFORMS: Platform[] = [
  { id: 'agilex-split-aloha', name: 'Agilex Split Aloha', maker: 'Agilex', group: 'dual', image: 'media/robots/agilex-split-aloha.webp', traj: 9643, note: b('Dual-arm mobile platform.', '双臂移动平台。') },
  { id: 'agilex-cobot-magic', name: 'Agilex Cobot Magic', maker: 'Agilex', group: 'dual', image: 'media/robots/agilex-cobot-magic.webp', traj: 42454, note: b('Largest single-platform share.', '单平台占比最高。') },
  { id: 'galaxea-r1-lite', name: 'Galaxea R1 Lite', maker: 'Galaxea', group: 'dual', image: 'media/robots/galaxea-r1-lite.webp', traj: 8800, note: b('Dual-arm platform with a liftable torso.', '带可升降躯干的双臂平台。') },
  { id: 'galbot-g1', name: 'Galbot G1', maker: 'Galbot', group: 'half', image: 'media/robots/galbot-g1.webp', traj: 11316, note: b('Wheeled, torso-and-arms platform.', '轮式躯干加双臂平台。') },
  { id: 'realman-aida-l', name: 'Realman RMC-AIDA-L', maker: 'Realman', group: 'half', image: 'media/robots/realman-aida-l.webp', traj: 20067, note: b('Semi-humanoid service platform.', '半人形服务机器人平台。') },
  { id: 'realman-rs01', name: 'Realman RS-01', maker: 'Realman', group: 'half', image: 'media/robots/realman-rs01.webp', traj: 763, note: b('Compact dual-arm service robot.', '紧凑型双臂服务机器人。') },
  { id: 'realman-rs02', name: 'Realman RS-02', maker: 'Realman', group: 'half', image: 'media/robots/realman-rs02.webp', traj: 1297, note: b('Second Realman service body.', '睿尔曼的第二款服务本体。') },
  { id: 'tianqing-a2', name: 'Tianqing A2', maker: 'Tianqing', group: 'half', image: 'media/robots/tianqing-a2.webp', traj: 2018, note: b('Semi-humanoid platform.', '半人形平台。') },
  { id: 'tianqing-a2d', name: 'Tianqing A2-D', maker: 'Tianqing', group: 'half', image: 'media/robots/tianqing-a2d.webp', traj: 16170, note: b('A2 variant, second-largest Tianqing share.', 'A2 变体，天擎第二大占比。') },
  { id: 'leju-kuavo-4-lb', name: 'LEJU Kuavo 4 LB', maker: 'LEJU', group: 'half', image: 'media/robots/leju-kuavo-4-lb.webp', traj: 1440, dexterous: true, note: b('Semi-humanoid Kuavo body with dexterous hands.', '配灵巧手的半人形 Kuavo 本体。') },
  { id: 'airbot-mmk2', name: 'AIRBOT MMK2', maker: 'AIRBOT', group: 'half', image: 'media/robots/airbot-mmk2.webp', traj: 5901, dexterous: true, note: b('Mobile dual-arm platform with dexterous hands.', '配灵巧手的移动双臂平台。') },
  { id: 'ai2-alphabot-1s', name: 'AI2 AlphaBot 1s', maker: 'AI2 Robotics', group: 'half', image: 'media/robots/ai2-alphabot-1s.webp', traj: 15000, dexterous: true, note: b('Semi-humanoid with dexterous hands.', '配灵巧手的半人形平台。') },
  { id: 'ai2-alphabot-2', name: 'AI2 AlphaBot 2', maker: 'AI2 Robotics', group: 'half', image: 'media/robots/ai2-alphabot-2.webp', traj: 15916, dexterous: true, note: b('Second AlphaBot generation.', '第二代 AlphaBot。') },
  { id: 'leju-kuavo-4-pro', name: 'LEJU Kuavo 4 Pro', maker: 'LEJU', group: 'humanoid', image: 'media/robots/leju-kuavo-4-pro.webp', traj: 21742, dexterous: true, note: b('Humanoid with dexterous hands.', '配灵巧手的人形机器人。') },
  { id: 'unitree-g1edu', name: 'Unitree G1edu', maker: 'Unitree', group: 'humanoid', image: 'media/robots/unitree-g1edu.webp', traj: 10885, dexterous: true, note: b('Humanoid with dexterous hands.', '配灵巧手的人形机器人。') },
]

export const PLATFORM_TOTAL = PLATFORMS.reduce((n, p) => n + p.traj, 0)

/* --------------------------------------------------------------- scenarios */

export interface ScenarioGroup {
  id: 'residential' | 'commercial' | 'working'
  label: Bi
  items: { label: Bi; value: number }[]
}

export const SCENE_GROUPS: ScenarioGroup[] = [
  {
    id: 'residential', label: b('Residential', '住宅'),
    items: [
      { label: b('Kitchen', '厨房'), value: 35827 },
      { label: b('Bedroom', '卧室'), value: 7381 },
      { label: b('Living room', '客厅'), value: 7313 },
      { label: b("Children's room", '儿童房'), value: 3844 },
      { label: b('Home', '家庭'), value: 1877 },
    ],
  },
  {
    id: 'commercial', label: b('Commercial', '商业'),
    items: [
      { label: b('Restaurant', '餐厅'), value: 10582 },
      { label: b('Courier station', '快递站'), value: 3839 },
      { label: b('Supermarket', '超市'), value: 2393 },
      { label: b('Amusement park', '游乐园'), value: 1286 },
    ],
  },
  {
    id: 'working', label: b('Working', '工作'),
    items: [
      { label: b('Factory', '工厂'), value: 11243 },
      { label: b('Office', '办公室'), value: 10038 },
      { label: b('Warehouse', '仓库'), value: 6882 },
      { label: b('Classroom', '教室'), value: 2831 },
      { label: b('Laboratory', '实验室'), value: 2727 },
      { label: b('Laundry', '洗衣房'), value: 2233 },
      { label: b('Toll booth', '收费站'), value: 847 },
    ],
  },
]

export const SCENES = [
  { id: 'food', name: b('Prepare food', '准备食物'), group: b('Residential', '住宅'), image: 'media/scenes/food.webp' },
  { id: 'kitchen', name: b('Microwave meal', '微波炉加热'), group: b('Residential', '住宅'), image: 'media/scenes/kitchen.webp' },
  { id: 'toilet', name: b('Clean toilet', '清洁马桶'), group: b('Residential', '住宅'), image: 'media/scenes/toilet.webp' },
  { id: 'bedroom', name: b('Make bed', '整理床铺'), group: b('Residential', '住宅'), image: 'media/scenes/bedroom.webp' },
  { id: 'cloth', name: b('Fold clothes', '折叠衣物'), group: b('Residential', '住宅'), image: 'media/scenes/cloth.webp' },
  { id: 'supermarket', name: b('Sell goods', '商品售卖'), group: b('Commercial', '商业'), image: 'media/scenes/supermarket.webp' },
  { id: 'icecream', name: b('Make ice cream', '制作冰淇淋'), group: b('Commercial', '商业'), image: 'media/scenes/icecream.webp' },
  { id: 'recycle', name: b('Recycle rubbish', '垃圾分类'), group: b('Working', '工作'), image: 'media/scenes/recycle.webp' },
  { id: 'pipeline', name: b('Line work', '流水线作业'), group: b('Working', '工作'), image: 'media/scenes/pipeline.webp' },
] as const

/* ---------------------------------------------------------------- taxonomy */

export const TAXONOMY = {
  num: '02.3',
  label: b('Task taxonomy', '任务分类'),
  title: b('A task grid you can act on.', '一张可以据此行动的任务网格。'),
  lead: b(
    'Tasks are organised by two properties that change the control problem: how tightly the two arms must coordinate, and whether the object is rigid, hinged or deformable. The result is a six-cell grid rather than a flat list of 421 names — and every cell is populated with real demonstrations.',
    '任务按两种改变控制问题的属性组织：两条臂需要多紧密地协调，以及物体是刚性、铰链还是可变形。结果是一张六格网格，而不是 421 个名字的扁平列表——并且每一格都有真实演示。',
  ),
  stats: [
    { value: '421', label: b('Tasks', '任务') },
    { value: '36', label: b('Action verbs', '动作动词') },
    { value: '6', label: b('Taxonomy cells', '分类格') },
    { value: '2 × 3', label: b('coordination × object', '协调性 × 物体') },
  ],
  axisY: b('Bimanual coordination', '双臂协调性'),
  axisX: b('Object variability', '物体可变性'),
  rows: [
    { id: 'low', label: b('Low coordination', '低协调性'), sub: b('one hand stabilises, one acts', '一只手固定，一只手操作') },
    { id: 'high', label: b('High coordination', '高协调性'), sub: b('both hands shape one motion', '两只手共同塑造一个动作') },
  ],
  cols: [
    { id: 'rigid', label: b('Rigid objects', '刚性物体'), sub: b('stable geometry', '几何稳定') },
    { id: 'hinged', label: b('Hinged objects', '铰链物体'), sub: b('one rotational joint', '一个旋转关节') },
    { id: 'deformable', label: b('Deformable objects', '可变形物体'), sub: b('shape changes under load', '受力后形状改变') },
  ],
} as const

export interface Demo {
  id: string
  row: 'low' | 'high'
  col: 'rigid' | 'hinged' | 'deformable'
  task: Bi
  video: string
  poster: string
  note: Bi
}

export const DEMOS: Demo[] = [
  { id: 'low-rigid', row: 'low', col: 'rigid', task: b('Carry Parts', '搬运零件'), video: 'media/demos/low-rigid.mp4', poster: 'media/demos/low-rigid.jpg', note: b('Low coordination · rigid', '低协调 · 刚性') },
  { id: 'low-hinge', row: 'low', col: 'hinged', task: b('Open Washer', '打开洗衣机'), video: 'media/demos/low-hinge.mp4', poster: 'media/demos/low-hinge.jpg', note: b('Low coordination · hinged', '低协调 · 铰链') },
  { id: 'low-deform', row: 'low', col: 'deformable', task: b('Flip Book', '翻动书籍'), video: 'media/demos/low-deform.mp4', poster: 'media/demos/low-deform.jpg', note: b('Low coordination · deformable', '低协调 · 可变形') },
  { id: 'high-rigid', row: 'high', col: 'rigid', task: b('Arrange Books', '整理书籍'), video: 'media/demos/high-rigid.mp4', poster: 'media/demos/high-rigid.jpg', note: b('High coordination · rigid', '高协调 · 刚性') },
  { id: 'high-hinge', row: 'high', col: 'hinged', task: b('Heat Food', '加热食物'), video: 'media/demos/high-hinge.mp4', poster: 'media/demos/high-hinge.jpg', note: b('High coordination · hinged', '高协调 · 铰链') },
  { id: 'high-deform', row: 'high', col: 'deformable', task: b('Pass Pack', '传递包裹'), video: 'media/demos/high-deform.mp4', poster: 'media/demos/high-deform.jpg', note: b('High coordination · deformable', '高协调 · 可变形') },
]

/* ----------------------------------------------------------- action/object */

export const ACTION_GROUPS = [
  {
    id: 'low',
    label: b('Low coordination', '低协调性'),
    note: b('Top 8 verb types', '前 8 类动词'),
    items: [
      { name: 'grasp', value: 114469 }, { name: 'pick', value: 113147 }, { name: 'place', value: 108248 },
      { name: 'press', value: 4471 }, { name: 'pour', value: 3423 }, { name: 'push', value: 3147 },
      { name: 'receive', value: 2582 }, { name: 'wipe', value: 2223 },
    ],
  },
  {
    id: 'high',
    label: b('High coordination', '高协调性'),
    note: b('Top 8 verb types', '前 8 类动词'),
    items: [
      { name: 'grasp', value: 43964 }, { name: 'place', value: 38116 }, { name: 'pick', value: 37616 },
      { name: 'fold', value: 8299 }, { name: 'pull', value: 6606 }, { name: 'pour', value: 2550 },
      { name: 'push', value: 1711 }, { name: 'close', value: 1506 },
    ],
  },
] as const

export const OBJECT_GROUPS = [
  {
    id: 'rigid', label: b('Rigid', '刚性'),
    items: [
      { name: 'plate', value: 33621 }, { name: 'box', value: 25955 }, { name: 'cup', value: 17974 },
      { name: 'basket', value: 16027 }, { name: 'bread', value: 12230 }, { name: 'bowl', value: 12087 },
      { name: 'spoon', value: 9540 }, { name: 'peach', value: 9527 },
    ],
  },
  {
    id: 'hinged', label: b('Hinged', '铰链'),
    items: [
      { name: 'cabinet', value: 9275 }, { name: 'glasses case', value: 8277 }, { name: 'faucet', value: 3134 },
      { name: 'lid', value: 3009 }, { name: 'shoe box', value: 2818 }, { name: 'drawer', value: 907 },
      { name: 'parts', value: 547 }, { name: 'refrigerator', value: 261 },
    ],
  },
  {
    id: 'deformable', label: b('Deformable', '可变形'),
    items: [
      { name: 'clothes', value: 38151 }, { name: 'towel', value: 8485 }, { name: 'parcel', value: 4405 },
      { name: 'steamer', value: 3283 }, { name: 'baozi', value: 2691 }, { name: 'data cable', value: 2214 },
      { name: 'paper ball', value: 1834 }, { name: 'shirt', value: 1762 },
    ],
  },
] as const

/* ----------------------------------------------------------------- pyramid */

export const PYRAMID = {
  num: '03',
  label: b('Hierarchical annotation', '分层标注'),
  title: b('One episode, three levels of description.', '一条片段，三层描述。'),
  lead: b(
    'The same take is described at three altitudes. A sentence says what the episode is and how the table is arranged; a subtask label says what the hands are trying to do in a span of frames; a kinematics row says how each arm is moving in a single frame. The three levels share one clock and one episode id.',
    '同一条录制在三个高度上被描述。一句话说明片段是什么、桌面如何摆放；一个子任务标签说明双手在这段帧里试图做什么；一行运动学说明单帧中每条臂如何运动。三层共享同一个时钟与同一个片段 id。',
  ),
  total: 400,
  defaultIndex: 200,
  trajectory: b(
    'A basket and a pink peach are placed on a white table, the basket is on the left and the peach is on the right.',
    '白色桌面上放着一个篮子和一个粉色桃子，篮子居左，桃子居右。',
  ),
  source: b('Episode · tabletop transfer · 400 frames', '片段 · 桌面转移 · 400 帧'),
  hint: b('Drag the timeline or use the arrow keys. Frame-level values are read from the published annotation.', '拖动时间轴或使用方向键。帧级数值来自已发布的标注。'),
} as const

export interface FrameAnnotation {
  index: number
  image: string
  segment: Bi
  left: { dir: string; speed: string; acc: string; grip: string }
  right: { dir: string; speed: string; acc: string; grip: string }
}

const seg = {
  catchBasket: b('Right gripper catch basket.', '右夹爪抓住篮子。'),
  liftBasket: b('Right gripper lift basket.', '右夹爪抬起篮子。'),
  catchPeach: b('Left gripper catch peach.', '左夹爪抓住桃子。'),
  movePeach: b('Left gripper move peach over basket and release.', '左夹爪将桃子移到篮子上方并松开。'),
  leave: b('Left gripper leave basket.', '左夹爪离开篮子。'),
}

export const FRAMES: FrameAnnotation[] = [
  { index: 1, image: 'media/frames/00000.webp', segment: seg.catchBasket, left: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'open' }, right: { dir: 'forward', speed: 'high', acc: 'increasing', grip: 'open' } },
  { index: 50, image: 'media/frames/00010.webp', segment: seg.catchBasket, left: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'open' }, right: { dir: 'down', speed: 'low', acc: 'decreasing', grip: 'open' } },
  { index: 100, image: 'media/frames/00020.webp', segment: seg.catchBasket, left: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'open' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
  { index: 150, image: 'media/frames/00030.webp', segment: seg.liftBasket, left: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'open' }, right: { dir: 'up', speed: 'low', acc: 'increasing', grip: 'closed' } },
  { index: 200, image: 'media/frames/00040.webp', segment: seg.catchPeach, left: { dir: 'down', speed: 'high', acc: 'increasing', grip: 'open' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
  { index: 250, image: 'media/frames/00050.webp', segment: seg.catchPeach, left: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
  { index: 275, image: 'media/frames/00055.webp', segment: seg.movePeach, left: { dir: 'up', speed: 'high', acc: 'increasing', grip: 'closed' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
  { index: 300, image: 'media/frames/00060.webp', segment: seg.movePeach, left: { dir: 'right', speed: 'low', acc: 'decreasing', grip: 'closed' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
  { index: 350, image: 'media/frames/00070.webp', segment: seg.movePeach, left: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'open' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
  { index: 400, image: 'media/frames/00080.webp', segment: seg.leave, left: { dir: 'left', speed: 'high', acc: 'increasing', grip: 'open' }, right: { dir: 'stationary', speed: 'stationary', acc: 'constant', grip: 'closed' } },
]

/* -------------------------------------------------------------- comparison */

export const COMPARISON = {
  num: '04',
  label: b('Comparison', '对比'),
  title: b('Scale is common. Hierarchy is not.', '规模已不罕见，层级仍然稀缺。'),
  lead: b(
    'RoboCOIN is not the largest corpus in the table, and it does not claim to be. Its difference is the combination: the widest set of real embodiments, a task taxonomy that transfers across them, and an annotation hierarchy underneath every trajectory. The table is drawn from the original papers, as in the RoboMIND comparison.',
    'RoboCOIN 不是表中最大的语料库，也没有这样宣称。它的不同在于组合：最广的真实本体集合、可跨本体迁移的任务分类，以及每条轨迹下面的标注层级。表格数据取自各原始论文，与 RoboMIND 的对比表口径一致。',
  ),
  note: b('† Not a dataset in itself, but an aggregation of existing datasets. Counts are as reported by each source.', '† 其本身并非数据集，而是对现有数据集的聚合。数字按各来源报告。'),
  headers: {
    dataset: b('Dataset', '数据集'),
    arm: b('Arm', '机械臂构型'),
    embodiment: b('Bodies', '本体平台'),
    trajectory: b('Trajectories', '轨迹数量'),
    task: b('Tasks', '任务数量'),
    skill: b('Skills', '技能数量'),
    dexterous: b('Dexterous', '灵巧操作'),
    annotation: b('Annotation', '标注类型'),
    collection: b('Collection', '采集方式'),
  },
  cells: {
    dual: b('Dual-arm', '双臂'),
    single: b('Single-arm', '单臂'),
    mixed: b('Single + dual', '单双腕混合'),
    na: b('N/A', '不适用'),
    no: b('No', '否'),
    yes: b('Yes', '是'),
    flat: b('Flat', '扁平'),
    hierarchical: b('Hierarchical', '层级化'),
    scripted: b('Scripted', '脚本录制'),
    teleop: b('Human teleoperation', '人工遥操作'),
    mixed3070: b('30% teleop / 70% scripted', '30% 人工 / 70% 脚本'),
    mixed8515: b('85% teleop / 15% scripted', '85% 人工 / 15% 脚本'),
    aggregation: b('Dataset aggregation', '数据集聚合'),
  },
  rows: [
    { name: 'Pinto and Gupta', arm: 'dual', bodies: '1', traj: '50k', tasks: 'na', skills: '1', dexterous: 'no', annotation: 'no', collection: 'scripted' },
    { name: 'RoboNet', arm: 'single', bodies: '1', traj: '162k', tasks: 'na', skills: 'na', dexterous: 'no', annotation: 'no', collection: 'scripted' },
    { name: 'MT-Opt', arm: 'single', bodies: '1', traj: '800k', tasks: '12', skills: '1', dexterous: 'no', annotation: 'no', collection: 'scripted' },
    { name: 'BridgeData', arm: 'single', bodies: '1', traj: '7.2k', tasks: '71', skills: '4', dexterous: 'no', annotation: 'no', collection: 'teleop' },
    { name: 'BC-Z', arm: 'single', bodies: '1', traj: '26k', tasks: '100', skills: '3', dexterous: 'no', annotation: 'no', collection: 'teleop' },
    { name: 'RH20T', arm: 'single', bodies: '1', traj: '13k', tasks: '140', skills: '33', dexterous: 'no', annotation: 'no', collection: 'teleop' },
    { name: 'RoboSet', arm: 'single', bodies: '1', traj: '98k', tasks: '38', skills: '6', dexterous: 'no', annotation: 'no', collection: 'mixed3070' },
    { name: 'BridgeData V2', arm: 'single', bodies: '1', traj: '60k', tasks: 'na', skills: '13', dexterous: 'no', annotation: 'no', collection: 'mixed8515' },
    { name: 'DROID', arm: 'single', bodies: '1', traj: '76k', tasks: 'na', skills: '86', dexterous: 'no', annotation: 'no', collection: 'mixed3070' },
    { name: 'Open X-Embodiment', arm: 'mixed', bodies: '22', traj: '1.4M', tasks: '160k', skills: '217', dexterous: 'no', annotation: 'no', collection: 'aggregation' },
    { name: 'RoboMIND', arm: 'mixed', bodies: '4', traj: '107k', tasks: '479', skills: '38', dexterous: 'yes', annotation: 'flat', collection: 'teleop' },
    { name: 'AgiBot World Beta', arm: 'dual', bodies: '1', traj: '1M', tasks: '217', skills: '87', dexterous: 'no', annotation: 'flat', collection: 'teleop' },
    { name: 'Open Galaxea', arm: 'dual', bodies: '1', traj: '50k', tasks: '150', skills: '58', dexterous: 'yes', annotation: 'flat', collection: 'teleop' },
    { name: 'RoboCOIN (Ours)', arm: 'dual', bodies: '15', traj: '180K+', tasks: '421', skills: '36', dexterous: 'yes', annotation: 'hierarchical', collection: 'teleop', ours: true },
  ],
} as const

/* --------------------------------------------------------------- framework */

export const FRAMEWORK = {
  num: '05',
  label: b('CoRobot framework', 'CoRobot 框架'),
  title: b('The corpus ships with its own toolchain.', '语料库自带一套工具链。'),
  lead: b(
    'CoRobot is the processing layer between a robot and the corpus. It ingests a trajectory, normalises it through RTML, checks its quality, writes the three annotation levels, stores it atomically and serves it for training. Each step is a module, and each module can be used on its own.',
    'CoRobot 是机器人与语料库之间的处理层。它接收轨迹，用 RTML 规范化，检查质量，写入三层标注，原子化存储，并提供给训练使用。每一步都是一个模块，每个模块也可以单独使用。',
  ),
  figure: {
    num: '06',
    title: b('CoRobot, end to end', 'CoRobot 端到端流程'),
    tags: b('COLLECT · CONVERT · FORGE · STORE · MANAGE · TRAIN', '采集 · 转换 · 加工 · 存储 · 管理 · 训练'),
  },
  modules: [
    { id: 'collect', num: '01', name: 'DataCollect', desc: b('Capture and teleoperate across 15 robot platforms with one recording protocol.', '用一套采集协议，在 15 个机器人平台上完成采集与遥操作。'), io: { in: b('Robot + operator', '机器人 + 操作员'), out: b('Raw teleoperation episode', '原始遥操作片段') } },
    { id: 'convert', num: '02', name: 'DataConvert', desc: b('Convert between RLDS, HDF5 and LeRobot, keeping the source units and calibration.', '在 RLDS、HDF5 与 LeRobot 之间转换，保留源单位与标定。'), io: { in: b('Raw episode', '原始片段'), out: b('RLDS / HDF5 / LeRobot', 'RLDS / HDF5 / LeRobot') } },
    { id: 'forge', num: '03', name: 'DataForge', desc: b('Detect stutter, static frames and timestamp misalignment; propose scene, task and description labels.', '检测卡顿、静止帧与时间戳错位，并生成场景、任务与描述标签。'), io: { in: b('Normalised episode', '规范化片段'), out: b('QA flags + three-level labels', '质检标记 + 三层标注') } },
    { id: 'corpus', num: '04', name: 'RoboCOIN', desc: b('The released corpus: 15 bodies, 180K+ trajectories, 16 scenarios and 421 tasks.', '正式发布的语料库：15 种本体、18 万+ 轨迹、16 个场景、421 项任务。'), io: { in: b('Annotated episodes', '已标注片段'), out: b('RoboCOIN release', 'RoboCOIN 发布版') } },
    { id: 'manage', num: '05', name: 'DataManage', desc: b('Atomic storage and retrieval: search, visualise, extract and download one trajectory at a time.', '原子化存储与检索：搜索、可视化、逐条抽取与下载轨迹。'), io: { in: b('Atomic trajectory', '原子化轨迹'), out: b('Search · extract · download', '检索 · 抽取 · 下载') } },
    { id: 'train', num: '06', name: 'DataTrain', desc: b('Train OpenPI, RDT, ACT and custom embodied models on the normalised corpus.', '在规范化语料库上训练 OpenPI、RDT、ACT 与自定义具身模型。'), io: { in: b('Training split', '训练切分'), out: b('OpenPI / RDT / ACT checkpoints', 'OpenPI / RDT / ACT 权重') } },
  ],
  rtml: {
    title: b('RTML · Robot Trajectory Markup Language', 'RTML · 机器人轨迹标记语言'),
    body: b(
      'A trajectory enters the corpus as one RTML document: its devices, units, calibration, frame clock, segment boundaries and per-frame kinematics. Quality checks and annotations are written against the same document, so a downstream model never has to guess which convention a file used.',
      '一条轨迹以一份 RTML 文档进入语料库：设备、单位、标定、帧时钟、片段边界与逐帧运动学都记录在其中。质量检查与标注针对同一份文档写入，下游模型不必猜测某个文件用了哪套约定。',
    ),
  },
} as const

/* --------------------------------------------------------------- community */

export const COMMUNITY = {
  num: '06',
  label: b('Contributors', '共建机构'),
  title: b('Built with the labs that build the robots.', '与制造机器人的实验室共同构建。'),
  lead: b(
    'RoboCOIN is a collaboration between the Beijing Academy of Artificial Intelligence and the robotics companies and university groups whose platforms, operators and scenes make the corpus. The wall below lists the institutions that took part in the collection.',
    'RoboCOIN 由北京智源人工智能研究院与提供平台、操作员与场景的机器人公司和高校团队共同构建。下方列出参与采集的机构。',
  ),
} as const

export const USAGE = {
  num: '07',
  label: b('Usage', '使用'),
  title: b('Used, not just downloaded.', '不只是被下载。'),
  lead: b(
    'RoboCOIN is used well beyond its download totals. Vision-language-action policies are pre-trained or fine-tuned on it, world-action models learn how an action changes the scene, world models learn the physical world from its trajectories, and benchmarks score bimanual manipulation against it. The work comes from model teams, robot makers and university labs alike — the clearest sign that one corpus can serve several research directions at once.',
    'RoboCOIN 的用途远不止下载量。VLA 策略在它上面做预训练或微调，世界动作模型（WAM）从中学到动作如何改变场景，世界模型从它的轨迹里学习物理世界，评测基准则用它衡量双臂操作。使用方既有大模型团队，也有机器人厂商和高校实验室——我们认为，一个语料库能同时支撑多个研究方向，本身就是最直接的证明。',
  ),
} as const

export interface Institution { name: Bi; logo: string; href?: string }

export const INSTITUTIONS: Institution[] = [
  /* host */
  { name: b('BAAI', '智源研究院'), logo: 'logos/baai-community.png' },
  /* academic — row 1 */
  { name: b('Tsinghua University', '清华大学'), logo: 'logos/institutions/thu.webp', href: 'https://www.tsinghua.edu.cn/' },
  { name: b('Peking University', '北京大学'), logo: 'logos/institutions/pku.webp', href: 'https://www.pku.edu.cn/' },
  { name: b('UESTC', '电子科技大学'), logo: 'logos/institutions/uestc.webp', href: 'https://www.uestc.edu.cn/' },
  { name: b('BUPT', '北京邮电大学'), logo: 'logos/institutions/bupt.webp', href: 'https://www.bupt.edu.cn/' },
  { name: b('Harbin Institute of Technology', '哈尔滨工业大学'), logo: 'logos/institutions/hit.webp', href: 'https://www.hit.edu.cn/' },
  { name: b('Renmin University of China', '中国人民大学'), logo: 'logos/institutions/ruc.webp', href: 'https://www.ruc.edu.cn/' },
  { name: b('Chinese Academy of Sciences', '中国科学院'), logo: 'logos/institutions/cas.webp', href: 'https://www.cas.cn/' },
  /* academic — row 2 */
  { name: b('HUST', '华中科技大学'), logo: 'logos/institutions/hust.webp', href: 'https://www.hust.edu.cn/' },
  { name: b('University of Cambridge', '剑桥大学'), logo: 'logos/institutions/cambridge.webp', href: 'https://www.cam.ac.uk/' },
  { name: b('Harbin Engineering University', '哈尔滨工程大学'), logo: 'logos/institutions/heu.webp', href: 'https://www.hrbeu.edu.cn/' },
  { name: b('SWJTU', '西南交通大学'), logo: 'logos/institutions/swjtu.webp', href: 'https://www.swjtu.edu.cn/' },
  { name: b('Stanford University', '斯坦福大学'), logo: 'logos/institutions/stanford.webp', href: 'https://www.stanford.edu/' },
  { name: b('UC Berkeley', '加州大学伯克利分校'), logo: 'logos/institutions/berkeley.webp', href: 'https://www.berkeley.edu/' },
  /* industry — row 1 */
  { name: b('Ant Digital Technologies', '蚂蚁数科'), logo: 'logos/institutions/ant-digital.webp', href: 'https://antdigital.com/' },
  { name: b('Galbot', '银河通用'), logo: 'logos/institutions/galbot.webp', href: 'https://www.galbot.com' },
  { name: b('Galaxea', '星海图'), logo: 'logos/institutions/galaxea.webp', href: 'https://galaxea-ai.com' },
  { name: b('Leju Robotics', '乐聚机器人'), logo: 'logos/institutions/leju.webp', href: 'https://www.leju.com' },
  { name: b('Agilex Robotics', '松灵机器人'), logo: 'logos/institutions/agilex.webp', href: 'https://www.agilexrobots.com' },
  { name: b('TQ-Artisan', '软通天擎'), logo: 'logos/institutions/tianqing.webp', href: 'https://tqartisan.com' },
  /* industry — row 2 */
  { name: b('AI2 Robotics', '智平方机器人'), logo: 'logos/institutions/ai2.webp', href: 'https://ai2robotics.com' },
  { name: b('Realman Robotics', '睿尔曼智能'), logo: 'logos/institutions/realman.webp' },
  { name: b('Booster Robotics', '加速进化'), logo: 'logos/institutions/booster.webp', href: 'https://www.booster.tech' },
  { name: b('PsiBot', '灵初智能'), logo: 'logos/institutions/psibot.webp', href: 'https://www.psibot.ai' },
  { name: b('DORA Community', 'DORA 社区'), logo: 'logos/institutions/dora.webp', href: 'https://doracc.com' },
  { name: b('OpenLET', 'OpenLET'), logo: 'logos/institutions/openlet.webp' },
]

/* ----------------------------------------------------------------- release */

export const RELEASE = {
  num: '08',
  label: b('Release & cite', '发布与引用'),
  title: b('Open, with the data and the tools.', '开源，连同数据与工具。'),
  lead: b(
    'The dataset, the CoRobot toolchain and the technical report are released together. Start from the repository, read the report, or open the data manager to inspect a trajectory before downloading it.',
    '数据集、CoRobot 工具链与技术报告一起发布。可以从代码仓库开始，阅读报告，或打开数据管理工具，在下载前先检查一条轨迹。',
  ),
  status: b('Official open source · November 2025', '正式开源 · 2025 年 11 月'),
  facts: [
    { value: '15', label: b('Robot bodies', '机器人本体') },
    { value: '180K+', label: b('Real-world trajectories', '真实轨迹') },
    { value: 'Full', label: b('Toolchain', '工具链') },
  ],
  start: b('Get started', '开始使用'),
  startBody: b(
    'The install adds the reader, downloader and preview tools. Start from a released episode in the browser, then fetch only the trajectories you need.',
    '安装后即可获得读取、下载与预览工具。先在浏览器中查看已发布片段，再按需获取所需轨迹。',
  ),
  commands: [
    { label: b('Repository', '代码仓库'), code: 'git clone https://github.com/FlagOpen/RoboCOIN' },
    { label: b('Report', '技术报告'), code: 'arxiv.org/abs/2511.17441' },
    { label: b('Data manager', '数据管理'), code: 'flagopen.github.io/RoboCOIN-DataManager' },
  ],
  wechat: b('Scan to join the WeChat group for release notices and dataset support.', '扫码加入微信群，获取发布通知与数据集支持。'),
} as const

export const CITATION = {
  title: b('Citation', '引用'),
  intro: b('If you use RoboCOIN, please cite the technical report.', '如果使用 RoboCOIN，请引用技术报告。'),
  url: LINKS.report,
  bibtex: `@article{wu2025robocoin,
  title={Robocoin: An open-sourced bimanual robotic data collection for integrated manipulation},
  author={Wu, Shihan and Liu, Xuecheng and Xie, Shaoxuan and Wang, Pengwei and Li, Xinghang and Yang, Bowen and Li, Zhe and Zhu, Kai and Wu, Hongyu and Liu, Yiheng and Long, Zhaoye and Wang, Yue and Liu, Chong and Wang, Dihan and Ni, Ziqiang and Yang, Xiang and Liu, You and Feng, Ruoxuan and Xu, Runtian and Zhang, Lei and Huang, Denghang and Jin, Chenghao and Yin, Anlan and Wang, Xinlong and Sun, Zhenguo and Zhao, Junkai and Du, Mengfei and Cao, Mingyu and Chen, Xiansheng and Cheng, Hongyang and Zhang, Xiaojie and Fu, Yankai and Chen, Ning and Chi, Cheng and Chen, Sixiang and Lyu, Huaihai and Hao, Xiaoshuai and Wang, Yequan and Lei, Bo and Liu, Dong and Yang, Xi and Jiao, Yance and Pan, Tengfei and Zhang, Yunyan and Wang, Songjing and Zhang, Ziqian and Liu, Xu and Zhang, Ji and Meng, Caowei and Zhang, Zhizheng and Gao, Jiyang and Wang, Song and Leng, Xiaokun and Xie, Zhiqiang and Zhou, Zhenzhen and Huang, Peng and Yang, Wu and Guo, Yandong and Zhu, Yichao and Zheng, Suibing and Cheng, Hao and Ding, Xinmin and Yue, Yang and Wang, Huanqian and Chen, Chi and Pang, Jingrui and Qian, YuXi and Geng, Haoran and Gao, Lianli and Li, Haiyuan and Fang, Bin and Huang, Gao and Yang, Yaodong and Dong, Hao and Wang, He and Zhao, Hang and Mu, Yadong and Hu, Di and Zhao, Hao and Huang, Tiejun and Zhang, Shanghang and Lin, Yonghua and Wang, Zhongyuan and Yao, Guocai},
  journal={arXiv preprint arXiv:2511.17441},
  year={2025}
}`,
} as const

export const FOOTER = {
  releaseTitle: b('Release', '发布'),
  releaseBody: b(
    'Dataset, schema and toolchain are released under Apache-2.0.',
    '数据集、模式与工具链均以 Apache-2.0 发布。',
  ),
  contactTitle: b('Contact', '联系'),
  contactBody: b('Questions, corrections and new-platform contributions are handled through GitHub issues.', '问题、勘误与新平台接入请通过 GitHub issues 处理。'),
  teamTitle: b('Team', '团队'),
  teamBody: b('BAAI · AhaData Group, with the collaborating institutions listed above.', '北京智源人工智能研究院 · AhaData Group，以及上方列出的合作机构。'),
  rights: b('© 2025 Beijing Academy of Artificial Intelligence. All rights reserved.', '© 2025 北京智源人工智能研究院。保留所有权利。'),
  learnMore: b('Technical report', '技术报告'),
  learnMoreAria: b('Open the technical report', '打开技术报告'),
} as const
