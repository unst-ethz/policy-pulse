# From Dash prototype to a mature prototype (Vue 3 frontend)

Status: Phase 1 done; a Vue prototype covering phases 2–3 is in `web/` (branch `feature/api-phase1`, 2026-10-22). Dash was retired in 2026-12 with the move to AWS; the Vue app and the API are what runs.

## 1. Where we are

**Keep — this is the asset:**
- The data layer. `undl-ingest` fills MongoDB; the app reads it into an immutable `DataSnapshot` that is swapped atomically on reload; `ResolutionQueryEngine` answers agreement/alignment queries vectorised in NumPy; the data layer has unit + integration tests. None of it depends on Dash.
- The analytical ideas, already validated: agreement map, agreement timeline, agreement by subject,
  multilateral scatter, word cloud, country profile, case studies.
- One-command local setup (`init-env`) against a snapshot of production data.

**What holds it back:**
1. *UI, data loading and computation live in one process.* Every filter change is a server
   round-trip through Dash callbacks, and ~6k of ~9.6k lines are UI code with analytics embedded
   in it (e.g. the session-agreement timeline in `trends_page.py` returns either an `html.Div` or a
   JSON string).
2. *One page does too much.* `/trends` shares one filter panel across 6 tabs and needs callbacks to
   grey out filters and tabs depending on which tab is active (`_set_filter_disabled_states`,
   `grey_out_tabs_without_country`). That is an information-architecture smell: users can't tell
   why a control is disabled or what to do about it.
3. *No navigation.* The navbar links only to home; the breadcrumb is commented out; the profile
   page is only reachable through a link built from the current filters.
4. *No design system.* `dcc`, `feffery-antd` and raw `html` components are mixed; ~200 inline
   `style={}` dicts; colours hard-coded in Python; inconsistent loading/empty/error states.
5. *The six UN languages are unused.* Country names and subject labels exist in en/fr/es/ar/zh/ru,
   the UI is English only.
6. *Domain content needs review:* e.g. "African Group (Representative)" presets are five hand-picked
   countries; there is no methodology page for the agreement/consensus scores.
7. *Operational gaps:* CI only builds the image (no tests/lint gate), no HTTPS, site goes down on
   every deploy, `dash==4.0.0rc4` (a release candidate) in production, stale `app/requirements.txt`.

## 2. Target architecture

```
undl-ingest ──► MongoDB ──► API  (FastAPI + existing un_data_stream, in-memory snapshot)
                                │  OpenAPI ──► generated TypeScript client
                                ▼
                            web/ (Vue 3 + Vite + TS, static files behind nginx)
```

**Backend:** FastAPI around the existing snapshot/query engine (keeps gunicorn `--preload` and the
reloader). Endpoints return **data, not Plotly figures**. Pydantic models generate the OpenAPI
schema; `openapi-typescript` turns it into a typed client so the contract can't drift silently.
ETag keyed on the data version, so browsers/nginx can cache.

**Frontend (Vue 3):**

| Concern | Choice | Why |
|---|---|---|
| Build / language | Vite + TypeScript | standard |
| Routing / state | Vue Router; **filters live in the URL**; Pinia only for UI state | every view shareable |
| Data fetching | TanStack Query (Vue) | caching, loading/error states, request cancellation |
| Components | PrimeVue (or the partners' UN component library if one is mandated) | TreeSelect for the thesaurus, virtualised DataTable, accessible MultiSelect |
| Charts | ECharts via `vue-echarts`; D3 for bespoke pieces | maps, graphs, scatter, time series, word cloud extension, SVG export |
| i18n | `vue-i18n`, 6 UN languages incl. RTL for Arabic | data already supports it |

## 3. Information architecture & UX

Entity-centric pages, each with only the filters that apply to it:

| Page | Content |
|---|---|
| Home | recent resolutions, key stats, entry points ("pick a country", "pick a topic") |
| Resolutions | searchable/filterable table → **resolution detail page** (vote map, breakdown, subjects, UNDL link) — new |
| Country | the profile grown into a hub: voting record, agreement map + ranking, agreement over time, by subject |
| Compare | 2..n countries or groups (groups from M49 / actual UN regional groups) |
| Topics | thesaurus subjects + keywords: trends, word cloud, divisiveness (consensus) |
| Methodology & data | definitions of agreement/consensus scores, sources, coverage, last update |

Cross-cutting: active-filter chips; explain unavailable views instead of greying them out;
skeleton/empty/error states; per chart a "how to read this", export (SVG/PNG/CSV), a link to the
underlying resolutions and an accessible table alternative; WCAG 2.1 AA; responsive layouts; a
"data as of …" stamp.

**Extensibility:** a visualization is *API endpoint + Vue component + declared filters +
methodology text*, registered in one place, so new analyses (Security Council votes/vetoes, voting
bloc clustering, topic divisiveness over time, sponsorship) don't require rewiring.

## 4. Engineering maturity

- CI on every PR: ruff + pytest (API), ESLint + `vue-tsc` + Vitest (web), Playwright for 3–5
  critical flows; deploy only from green builds.
- Deployment: HTTPS, separate API and web containers, health-checked rollout, explicit
  `main` → staging and `stable` → production.
- Error tracking (Sentry / self-hosted GlitchTip).
- Hygiene: remove `app/requirements.txt`, fill in the `pyproject` description, move committed
  data dumps out of `notebooks/`.

## 5. Phases

1. **API first** — extract the analytics out of the Dash callbacks into framework-free functions,
   put FastAPI on top, test it. Dash keeps working the whole time and calls the same functions, so
   it doubles as a parity oracle.
2. **Vue skeleton** — design tokens, layout, navigation, i18n, URL-backed filter model, CI.
3. **Port pages by value** — Resolutions + detail → Country → Compare → Topics → Home, each with
   a parity check against Dash.
4. **Switch over** — retire Dash (delete `app/features`, `app/pages`, `app/assets`,
   `app/__main__.py`), methodology page, accessibility pass, then new visualizations.

Open questions for the UN partners: primary audience (delegates, analysts, researchers, public);
mandated design system / style guide; required languages at launch; hosting (ETH VM vs UN infra);
any need for authentication.

---

## 6. Phase 1 — detailed tasks

Principle: **one implementation per computation.** Every number the API serves is produced by a
Dash-free function in `app/un_data_stream/analysis/`, and the Dash feature that showed it before
now calls that same function. Behaviour is pinned by comparing the refactored Dash paths against
outputs captured from the pre-refactor code.

Layout decision: the API lives in `app/api/` rather than a new top-level package. It reuses the
installed `app` package, the Dockerfile already copies `app/`, and once Dash is retired (phase 4)
`app/` simply *is* the backend. `app/data.py` stays the reload-aware reference-data module (names,
membership periods, trees); it has no Dash dependency.

| # | Task | Status |
|---|---|---|
| T1 | `analysis/keywords.py`: keyword/subject indices + keyword-expression matching (from `wordcloud_interactive`), cached per snapshot instead of via `invalidate()` hooks | done |
| T2 | `analysis/filtering.py`: `ResolutionFilter` + `filter_resolutions()` (from `filtered_resolutions` / CSV export) | done |
| T3 | `analysis/agreement.py`: agreement map, session timeline (from `trends_page`), agreement by subject | done |
| T4 | `analysis/word_cloud.py`: ranked cloud terms with searchable counts + consensus (from `_build_wordcloud`, minus layout/colours) | done |
| T5 | `analysis/profile.py` + `analysis/overview.py`: country profile, dataset stats, recent resolutions | done |
| T6 | Dash call sites switched to T1–T5; parity verified against pre-refactor outputs | done |
| T7 | FastAPI app (`app/api/`): schemas, filter dependency, `lang`, error handling, CORS, ETag/data-version, reloader in lifespan | done |
| T8 | Endpoints (see below) | done |
| T9 | Tests: unit tests for T1–T5 on synthetic data, API integration tests against the database | done |
| T10 | Run scripts (`uv run start-api`), Docker command, README / deployment docs | done |

### API surface (v1)

All under `/api/v1`. Shared filter query params: `start_date`, `end_date` (YYYY-MM-DD),
`subject` (repeatable), `country`, `country_mode` (`voted` | `member` | `none`), `keyword`
(`,` = OR, `&` = AND, `"…"` = exact). `lang` selects names/labels (en, fr, es, ar, zh, ru).

| Endpoint | Replaces |
|---|---|
| `GET /meta` | data date range, counts, data version / last ingestion |
| `GET /countries`, `GET /countries/{iso3}` | country dropdown, membership/participation ranges |
| `GET /regions/tree`, `GET /subjects/tree` | the two AntD tree selects |
| `GET /resolutions` (paginated, sortable), `GET /resolutions.csv` | resolution list, CSV download |
| `GET /resolutions/recent` | home page "recent updates" |
| `GET /resolutions/{undl_id}` | (new) resolution detail incl. every country's vote |
| `GET /stats/overview` | home page "at a quick glance" |
| `GET /agreement/map` | agreement choropleth |
| `GET /agreement/timeline` | agreement timeline |
| `GET /agreement/by-subject` | agreement by subject |
| `GET /multilateral` | multilateral scatter |
| `GET /keywords/cloud` | word cloud |
| `GET /countries/{iso3}/profile` | country profile page |

### Phase 1 outcome (2026-10-22)

- `app/un_data_stream/analysis/` gained `filtering`, `keywords`, `agreement`, `word_cloud`,
  `profile`, `overview`. The Dash features now call these: `app/features` + `app/pages` lost ~980
  lines and gained ~115 (`wordcloud_interactive.py` alone shrank by ~500).
- Parity: 130 outputs of the Dash code paths (filtered sets per tab, figures, profile pages, CSV
  exports, resolution lists, timeline data, …) were captured before the refactor and are
  byte-identical after it.
- The keyword index is cached per snapshot (identity), so the word cloud's `invalidate()` hook is
  gone — a reload can't leave it stale.
- `app/api/`: 16 endpoints, OpenAPI at `/api/openapi.json`, docs at `/api/docs`, ETag/304 keyed
  on the data version, gzip, CORS for the Vite dev server, reloader started per worker in the
  lifespan. Verified under the production command (gunicorn + uvicorn workers + `--preload`).
- Tests: 120 → 228. Unit tests for every analysis module on a hand-checkable synthetic world
  (`tests/unit/conftest.py`), API integration tests (`tests/integration/test_api.py`).

### Behaviour found during extraction (kept as-is; needs a decision)

Phase 1 deliberately preserved behaviour, so these are reproduced by both Dash and the API:

1. **"Agreed" pair filter counts two non-votes as agreement.** `filter_by_pair_agreement` compares
   raw codes, so X/X matches — which includes every resolution adopted without a vote (~72% of
   the table). The resolution list's "Agreed" option is inflated by these.
2. **Profile "did not vote" includes resolutions adopted without a vote.** E.g. Switzerland since
   2002: 5,994 of 8,109 "absent". Should probably be computed over recorded votes only, with
   non-recorded adoptions shown separately.
3. **Home stats card mislabel.** "10,631 resolutions with assigned subjects" is the number of
   (resolution, subject) links; 9,692 resolutions have a subject. The API returns both numbers.
4. **Choropleth consensus scale.** The code means to anchor the scale on resolutions where the
   main country voted, but its condition (`country1 in all_resolutions.columns`) is never true, so
   it uses all filtered resolutions.
5. **CSV export ignores the country participation filter** while the list it sits under applies it.
6. Agreement-by-subject row order depended on hash seed (the UI sorts afterwards, so invisible);
   the shared function now sorts by subject id.

### Phase 2 — first steps

- Scaffold `web/` (Vite + Vue 3 + TS, Vue Router, Pinia, TanStack Query, PrimeVue, vue-i18n,
  ECharts), dev proxy `/api` → `:8000`.
- Generate the TS client from `/api/openapi.json` (`openapi-typescript`), checked in CI.
- URL-backed filter model mirroring the API's filter parameters.
- CI workflow: ruff + pytest (unit always, integration against the snapshot image), and lint /
  type-check / test for `web/`.
- Decide items 1–5 above with the team before porting the affected views.

## 7. Vue prototype (2026-10-22)

A working prototype in `web/` (see `web/README.md`), so the partners can react to something real
before the remaining phase 2 infrastructure is built.

Built:
- Vite + Vue 3 + TypeScript, Vue Router, TanStack Query, typed client generated from the API's
  OpenAPI schema (`npm run gen:api`), Reka UI (headless) for pickers, ECharts + d3-geo (Equal
  Earth) for the map, timeline and scatter, d3-cloud for the word cloud.
- Pages: home (latest recorded vote as a vote board), resolutions (filters, sort, pagination,
  votes of chosen countries, CSV), resolution detail (vote map + board, subjects, keywords),
  countries index, country hub (overview, who votes alike map + rankings, agreement over time,
  by topic, notable votes), topics (word cloud), alignment (scatter), about the data.
- All state in the URL; one filter row per page showing only the filters that apply.
- Light and dark mode; right-to-left layout for Arabic; UI strings in English and French, data
  names in all six UN languages. Every chart has a table view.
- Checks: `vue-tsc` type check, Vitest unit tests, an i18n key checker. Each page was rendered
  headless at desktop and phone width, in dark mode and in Arabic, with no console errors.

Presentation choices that differ from Dash (not data fixes; the API is unchanged):
- The board, map and tally count "did not vote" only for states that were UN members on the
  adoption date (vote columns exist for the Soviet Union etc. on every resolution).
- The country agreement map is centred on that country's average agreement by default, so blue
  means "more like it than most" — on a fixed 0–1 scale nearly every country is the same blue.
- The vote chips stay empty on resolutions adopted without a recorded vote.

Not done yet: CI for `web/`, Playwright end-to-end tests, a production container for `web/`
(nginx serving `dist/`, proxying `/api`), Arabic/Chinese/Russian/Spanish UI strings, a compare
page for more than one country at a time, and the five behaviour decisions listed in section 6.

## 8. Sponsorship, topic pages and recurring resolutions (2026-11-04)

Ideas for using `resolution_sponsor` (filled by `derive-resolution-sponsors` in `../undl-ingest`), which the app does not read yet. Nothing here is built.

### The data, as of the local ingestion of 2026-11-03

- 290k rows over all 20,833 resolutions; 198 countries appear as sponsors. Each row is a sponsor (name, country code for states, type `state`/`observer`/`un_body`/`group`, kind `original`/`additional`) or a placeholder with a `note` saying why no sponsor could be read.
- Coverage follows the catalogue: resolutions with sponsors are ~0% in the 1940s–60s, 7% in the 1970s, 15% in the 1980s, 29% in the 1990s and ~90% from 2000 on (10,665 placeholders say "no draft backlinked"). Every sponsorship view has to state its coverage, so a gap never reads as "never sponsored".
- Of the 9.5k resolutions with sponsors, 6.7k were adopted without a vote. Sponsorship is the signal exactly where vote-based agreement is silent.
- Sponsors almost always vote yes on their own texts: of ~91k sponsor votes on recorded votes, 88k Y, 2.5k X, 127 A, 21 N.
- Median 34 state sponsors per sponsored resolution, 95th percentile 106, so "original sponsor" says much more than "sponsor".
- Clean-up before use: "State of Palestine" and "Palestine" are separate sponsors; ~3k `un_body` rows (mostly 5th/2nd Committee chairs, GA President) should be excluded from country views by default; groups (G77, African Group) have no country code.

### Features

- **Resolutions:** filter by sponsor country, optionally original sponsors only, and by "has sponsorship data".
- **Resolution page:** sponsor list split into original and additional; sponsors highlighted on the vote map.
- **Country page:** sponsored resolutions (list, grouped by subject); sponsorship over time (per year, original vs additional); how other countries vote on resolutions this country sponsored (who opposes its agenda); "sponsored but did not vote yes" cases under notable votes.
- **Sponsorship page** (questions across countries): co-sponsorship agreement map or network (who sponsors with whom, also covering the resolutions adopted without a vote); most active sponsors by subject and period; coalitions and how cross-regional they are; a coverage explainer.
- **Topics, reworked:** `/topics` becomes the subject tree with the common-keywords cloud as an entry point; `/topics/:subject` shows resolutions and consensus over time, the leading original sponsors, the most divisive votes, the subject's keyword cloud and its recurring resolutions.

### Recurring resolutions

Nothing in the data marks a recurrence yet: `agenda` is empty for every resolution since session 55 (the ingest parser does not fill it) and `related_documents` is set on 5.

A first cut by normalized title (lowercased, the "resolution / adopted by the General Assembly" suffix stripped) over sessions 55–80 gives 793 recurring titles covering 6,903 of 8,729 resolutions (79%). Not yet checked for false matches. Known problems:

- 75 titles occur several times in one session, mostly budget items ("Financing of UNIFIL" 30 times over 25 sessions); title alone cannot order these. The agenda item or the draft symbol could.
- Renamed or merged texts break the chain. The "Recalling its resolution …" references in the text would be the most reliable link but need the full texts.
- Recurrence is not always annual ("Rights of the child": 76, 78, 80), so link to the previous resolution in the series, not the previous session.

Plan: group into series by normalized title (plus the agenda item once ingest fills it), flag ambiguous series instead of guessing, add text references later.

Use on the resolution page: "Previous version: A/RES/78/187", a link to the UN80 diff viewer (`https://diff.un-two-zero.org/?symbol1=<old>&symbol2=<new>`; no API or embed, it renders client-side, so link only), sponsors who joined or left, and countries whose vote changed. On the country page: recurring texts the country stopped (or started) sponsoring, with the year and the diff link.

### Order

1. API: sponsors on the resolution endpoints, sponsor filter, `/countries/{iso3}/sponsorship`; merge the Palestine duplicate, exclude UN bodies from country views. **Done 2026-11-04** (built on Postgres, now reads `derived.sponsors` from MongoDB): `sponsor`, `original_sponsor`, `sponsorship_known` filter parameters on every filtered endpoint; `sponsor_count` (null = unknown) on list items; `sponsors` + `sponsorship_note` on the detail; `/countries/{iso3}/sponsorship` with per-year counts, top-level domains, other countries' votes on its sponsored texts and the "sponsored but not yes" list. State names come from the country table, so the catalogue's spelling variants don't show. Not done: sponsors in the CSV export.
2. Resolution and country pages; sponsor notable votes.
3. Topic pages, with leading sponsors.
4. Sponsorship page, with co-sponsorship agreement.
5. Recurring series: detection, then the "what changed" panel.

Decided: the app reads MongoDB (branch `feature/api-mongodb`); sponsors come from `derived.sponsors` on the `resolutions` documents, as `undl-ingest`'s loaders now write them.
