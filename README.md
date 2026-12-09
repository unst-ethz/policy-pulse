# Policy Pulse

Policy Pulse is a project of the UN-ETH Student Team that aims to create a powerful interactive data analysis platform for UN voting records.

Website: https://d3g2ze5nn8nxzv.cloudfront.net (the old http://unst-dev.vsos.ethz.ch/ redirects there)

## Development

- `app/` is the data layer and the HTTP API (`app/api/`), `web/` is the Vue 3 frontend,
  `tests/` covers the data layer, the analyses and the API
- Dependencies are managed with [uv](https://docs.astral.sh/uv/): `uv sync`

```bash
uv sync                  # install dependencies
uv run init-env          # start a local database with a copy of the production data (see below)
uv run start-api         # HTTP API: http://127.0.0.1:8000/api/docs
uv run pytest            # tests (integration tests skip themselves without the database)
```

The Vue 3 frontend lives in `web/` (see [web/README.md](web/README.md)): with the API running,
`cd web && npm install && npm run dev` serves it on http://localhost:5173. The plan and its status
are in [plans/frontend_maturation_plan.md](plans/frontend_maturation_plan.md).

## Code layout

```
app/un_data_stream/data/       loading from MongoDB, the precomputed vote arrays, periodic reload
app/un_data_stream/analysis/   every analysis, framework-free: filtering, keywords, agreement,
                               word cloud, country profile, overview
app/data.py                    the loaded data plus country names, membership periods, trees
app/country_utils.py           M49 regions (config/m49_regional_groupings.csv)
app/api/                       FastAPI: routes, query parameters, response schemas
web/                           the Vue 3 frontend (prototype), on top of app/api
```

New analyses go into `app/un_data_stream/analysis/` as plain functions with unit tests on the
synthetic data in `tests/unit/conftest.py`; the API and the UI then only present them.

## HTTP API

`uv run start-api` serves the API on port 8000 (`POLICY_PULSE_API_PORT` to change it). The
interactive documentation at `/api/docs` lists every endpoint with its parameters, and
`/api/openapi.json` is the schema the frontend's TypeScript client is generated from.

- Endpoints live under `/api/v1`. List and analysis endpoints share one set of filter parameters
  (`start_date`, `end_date`, `subject`, `country`, `country_mode`, `keyword`); `lang` picks the
  language of country and subject names (en, fr, es, ar, zh, ru).
- Responses carry an `ETag` and an `X-Data-Version` header; repeat requests with `If-None-Match`
  get a `304` until the data is reloaded.
- Browsers may call it from the origins in `POLICY_PULSE_CORS_ORIGINS` (comma-separated; defaults
  to the Vite dev server, `http://localhost:5173`).
- Startup loads the data (about 25 s), so `--reload` restarts are slow.

## Local database

The app is a read-only consumer of a MongoDB database that the separate `undl-ingest` repo fills. `init-env` starts a local MongoDB for it:

```bash
uv run init-env
```

That writes a `.env` if you don't have one, pulls and starts the database, waits for it to be healthy, then connects through the app's own settings and counts the core collections, so it fails loudly if the database came up empty rather than leaving you to discover it as a blank page. When it prints `Ready`, `uv run start-api` will work.

> **Not yet a snapshot.** The MongoDB dev snapshot (a weekly dump of production) does not exist yet, so `docker-compose.yml` starts an *empty* `mongodb-atlas-local` and `init-env` stops at its data check. Until then, copy the dev cluster `pp-dev` into it (ask for a read-only `pp-dev` URI):
>
> ```bash
> docker run --rm --network host mongo:8.0 sh -c 'mongodump --uri="<pp-dev URI>" --db=policy_pulse --archive | mongorestore --uri="mongodb://localhost:27017/?directConnection=true" --archive --drop'
> ```
>
> The sections below describe how it works once the snapshot is in place.

If port 27017 is already taken by a MongoDB of your own:

```bash
POLICY_PULSE_DB_PORT=27018 uv run init-env       # remember to set the port in MONGODB_URI in .env too
```

### Without the Python wrapper

`init-env` is a convenience around `docker-compose.yml`; everything it does can be done by hand:

```bash
cp .env.example .env
docker compose pull
docker compose up -d
docker compose ps        # wait for the healthcheck to say "healthy"
```

The container is `policy-pulse-mongo`, listening on `127.0.0.1:27017`, database `policy_pulse`, no credentials.

### Updating to a newer snapshot

```bash
uv run update-db          # --force re-seeds even when you are already current
```

It pulls the newest image, wipes the data volume, re-seeds, and prints the row counts with the
change against what you had. Restart the app afterwards — data is read once, at import.

Note that **`docker compose pull && docker compose up -d` does not update the data.** It recreates
the container on the new image, but the image restores its dump only into a *fresh* data
directory, so the old volume is served as-is: new image, old rows, healthy container, no warning.
The volume has to go, which is what `update-db` does (and why it skips the wipe when it can tell
you are already current — it keeps a marker inside the volume recording what seeded it). By hand:

```bash
docker compose pull && docker compose down -v && docker compose up -d
```

Either way this **discards anything you changed in the local database** — it is a disposable copy
of the snapshot, not somewhere to keep work.

### What the data is

A **snapshot**, not a live mirror: once it exists it is published weekly, so expect it to be a few days behind production.

## Deployment

Policy Pulse runs on AWS (eu-north-1): the Vue app as static files on S3 behind CloudFront, the API as an always-on Fargate service behind API Gateway, both under one CloudFront URL (`/api/*` goes to the API). The data comes from MongoDB Atlas (`pp-prd`), which `undl-ingest` fills on a schedule.

- **Deploy**: merge to `main`. `deploy.yml` runs the CI, pushes the API image to ECR as `:<sha>` and `:main` and redeploys the ECS service, and syncs the built web app to S3. The API is back about a minute later, once its new task has loaded the data; some API requests can fail during that minute.
- **Caching**: CloudFront caches API responses for 15 minutes, so new data shows up at most 15 minutes after an ingest or deploy.
- **Rollback**: revert the commit on `main`, or tag an older `:<sha>` in ECR as `:main` again and redeploy the service.

Everything else (the infrastructure, secrets, logs, costs) is in [policy-pulse-infra](https://github.com/unst-ethz/policy-pulse-infra).
