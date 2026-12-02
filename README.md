# RoboCOIN release page

The public release page for **RoboCOIN**, a multi-embodiment bimanual manipulation
corpus from BAAI's AhaData Group.

The editorial system — the two-column article with contents and margin notes, the
journal-cover hero, the figure grammar, the light/dark theme and the bilingual
switch — follows the design of the [HumanCOIN](https://flagopen.github.io/HumanCOIN/)
release page. RoboCOIN's own content, data and assets are used throughout.

## Stack

- Vite 6 + Vue 3 + TypeScript. No chart library; every figure is HTML/CSS or SVG.
- Self-hosted Jost (body) and Montserrat (display) variable fonts.
- No analytics, no third-party requests at runtime.

## Commands

```bash
npm install
npm run dev        # http://127.0.0.1:5181 (or the next free port)
npm run typecheck
npm run build      # -> dist/
npm run preview
npm run downloads:sync  # refresh src/data/downloads.json from the stats API
```

`base` is `./`, so the build can be dropped into a GitHub Pages project path
without changing the config. Public assets are referenced relatively
(`media/...`, `logos/...`), so they resolve both at a domain root and under
`/RoboCOIN/`.

## Usage numbers

Section 07 (Usage) carries the numbers: a cumulative download curve (Hugging
Face and ModelScope merged), the ten most-downloaded datasets, a world map of
affiliation appearances, and the VLA / WAM / world-model / benchmark lists.
Section 06 (Contributors) is the institution wall alone.

The cover carries a one-line news item announcing the download milestone and
linking to the Usage section; its "100M" is hard-coded until the wording is
settled, so keep it out of sync scripts.

The download figures come from the RoboCOIN stats API
(`http://62.234.81.53:8000`): `/api/v1/downloads/timeseries` for the merged
curve and `/api/v1/downloads` for the top repositories. The API is **http-only
and sends no CORS headers** — a browser on the https Pages site cannot call it
and would also hit mixed content. So the page never fetches at runtime:
`npm run downloads:sync` snapshots the responses into
`src/data/downloads.json` and `src/data/usage-countries.json`, and the
components render those files. Run the sync
before a release build (or wire it into a scheduled Action).

The affiliation map is snapshotted from `/api/v1/papers/countries` into
`src/data/usage-countries.json`; `src/data/usage-map.ts` keeps only the dotted
world silhouette (reused from the AhaData Group usage map), the country anchors
and their bilingual labels. Marks are coloured on a **log** scale so that a
country with one mention still gets a readable tint.

## Daily refresh (GitHub Actions)

`.github/workflows/daily-stats.yml` runs at **09:17 Asia/Shanghai** (and on
manual dispatch): it re-snapshots the three stats endpoints, commits
`src/data/downloads.json` and `src/data/usage-countries.json` back to the site
branch, rebuilds and force-pushes `dist/` to `gh-pages`.

Two repository details matter:

- The job always checks out the **`homepage`** branch (`env.SITE_BRANCH`),
  because that is where the site source lives.
- GitHub only fires `schedule` for workflows on the repository's **default
  branch**. The default here is `main`, so keep a copy of this workflow on
  `main`; without it the cron never runs and only manual "Run workflow" works.

No extra secret is needed: the job uses the automatic `GITHUB_TOKEN` with
`contents: write` to push the site branch and `gh-pages`. The install step uses
`npm install --no-package-lock` because the repo has no lockfile yet — add one
and switch to `npm ci` for reproducible builds.

## Deploy

The site is built for `https://flagopen.github.io/RoboCOIN/`. To publish:

```bash
REPO_URL=git@github.com:FlagOpen/RoboCOIN.git npm run deploy:pages
```

The script builds, copies `dist/` into a fresh temporary repository, commits it
with `git add -A -f` (so no parent `.gitignore` can swallow `media/`), and force
pushes it to `gh-pages`. Set the Pages source to `gh-pages / (root)` once.

## Assets and data

Everything under `public/` was taken from the published RoboCOIN release page
(`flagopen.github.io/RoboCOIN`) and re-encoded for this build:

- `media/robots/` — 15 transparent platform renders, trimmed and resized.
- `media/scenes/` — the nine published scene photographs.
- `media/frames/` — ten annotated frames of the peach-and-basket episode.
- `media/demos/` — 18-second excerpts of the six task demos, re-encoded to 960 px.
- `media/hero/` — the 110-second release film, re-encoded to 1280 px with poster.
- `logos/institutions/` — the collaborating-institution marks.
- `logos/robocoin-*.png` — the wordmark (light and dark versions).

Numbers in the figures come from the release's published data: platform trajectory
counts, scene counts, action-tag counts and object-tag counts. Derived totals are
labelled as such in the copy. The task-grid videos are representative excerpts,
not the full task set.

## Layout notes

- The CoRobot framework section is an HTML/SVG flow: six modules on a dashed
  pipeline, with a hover/tap readout for input, output and responsibility. No
  bitmap diagram is used.
- The data-distribution figure is an animated light data plate that follows the
  structure of Fig. 3 in the technical report: a radial platform constellation
  around a category donut, a 100% scene ribbon, two collaboration charts and
  three object charts on log scales. On scroll it draws the donut, grows the
  ribbon and bars, counts the metrics up, and floats the robot renders; hovering
  a robot, scene or bar updates a readout. Full action/object counts live in
  `src/data/fig3.ts`.

- Section titles use the `--fs-h2` step; the cover is the only `--fs-h1`.
- Dense figures stay on light paper in the dark theme, so their chart inks keep
  their contrast. The community wall is treated the same way.
- Usage (07) is its own section: download curve, top datasets and the usage map
  sit in a 25 / 25 / 50 grid whose columns share one height, with the selected
  research use (VLA / WAM / world models / benchmarks) underneath. Brand marks
  live in `public/logos/works/`; in the dark theme the figure body gets the same
  paper plate as the institution wall, while the section head stays on the page
  ground.
- The fixed contents and margin-note rails only appear at ≥1360 px, matching the
  source design; the QR card is hidden on phones.
- All sections are imported synchronously so deep links and scroll-spy positions
  are stable before images finish loading.
