// Snapshot the RoboCOIN download statistics into src/data/downloads.json so the
// release page can render the download curve and the top-datasets chart without
// calling the stats API from the browser (the API is http-only and does not
// send CORS headers, which an https GitHub Pages deployment cannot reach).
//
// Usage: node scripts/fetch_downloads.mjs [days]

import { writeFile } from 'node:fs/promises'

const API = process.env.ROBOCOIN_STATS_API ?? 'http://62.234.81.53:8000'
const DAYS = Number(process.argv[2] ?? 365)

const get = async (path) => {
  const response = await fetch(`${API}${path}`)
  if (!response.ok) throw new Error(`${path} returned ${response.status} ${response.statusText}`)
  const body = await response.json()
  if (body?.code !== 0) throw new Error(`${path} error: ${body?.message ?? 'unknown'}`)
  return body.data
}

const trend = (await get(`/api/v1/downloads/timeseries?days=${DAYS}`)).trends[0]
const list = await get('/api/v1/downloads?page=1&page_size=10')
const countries = await get('/api/v1/papers/countries')

const snapshot = {
  generatedAt: new Date().toISOString(),
  asOf: trend.points.at(-1)?.date ?? null,
  total: trend.total,
  repos: list.total,
  series: trend.points.map(({ date, cumulative }) => [date, cumulative]),
  top: list.items.map(({ repo_id, source, downloads, url }) => ({ repo: repo_id, source, downloads, url })),
}

const out = new URL('../src/data/downloads.json', import.meta.url)
await writeFile(out, `${JSON.stringify(snapshot, null, 2)}\n`)

// Affiliation countries for the usage map; coordinates stay in usage-map.ts.
const map = {
  generatedAt: snapshot.generatedAt,
  papersWithAffiliations: countries.papers_with_affiliations,
  items: countries.items.map(({ country_code, country_name, papers, unit_mentions, unique_units }) => ({
    code: country_code,
    name: country_name,
    papers,
    mentions: unit_mentions,
    units: unique_units,
  })),
}
const mapOut = new URL('../src/data/usage-countries.json', import.meta.url)
await writeFile(mapOut, `${JSON.stringify(map, null, 2)}\n`)

console.log(
  `wrote ${snapshot.series.length} points · top ${snapshot.top.length} · ${snapshot.total.toLocaleString('en-US')} downloads as of ${snapshot.asOf} · ${map.items.length} countries`,
)
