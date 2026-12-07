/**
 * The family this release belongs to.
 *
 * HumanCOIN and RoboCOIN are the two corpora of the AhaData Group; the group
 * itself publishes the hub page. The masthead's "More research" menu is the
 * only place the family is listed, so the three destinations live here and the
 * component only decides which one is the page the reader is already on.
 */

export const GROUP = {
  home: 'https://baai-ahadata.github.io/',
  robocoin: 'https://flagopen.github.io/RoboCOIN/',
  humancoin: 'https://flagopen.github.io/HumanCOIN/',
} as const

export interface GroupRelease {
  id: 'robocoin' | 'humancoin'
  year: string
  name: string
  href: string
  /** The release whose page the menu is rendered on: marked, and links to the top. */
  current: boolean
}

export function groupReleases(current: GroupRelease['id']): GroupRelease[] {
  const rows: GroupRelease[] = [
    { id: 'robocoin', year: '2025', name: 'RoboCOIN', href: GROUP.robocoin, current: false },
    { id: 'humancoin', year: '2026', name: 'HumanCOIN', href: GROUP.humancoin, current: false },
  ]

  return rows.map((row) =>
    row.id === current ? { ...row, href: '#top', current: true } : row,
  )
}
