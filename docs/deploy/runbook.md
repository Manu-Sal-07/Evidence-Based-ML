# Deploy runbook

What week 12 actually produced: everything needed to run this system on any
VM with Docker, verified by running it — not a live URL. Sri chose
"deployment artifacts only" over provisioning a real server (see the
week-12 build session): no domain, no cloud bill, no credentials only he can
provide, and nothing here needed any of those to be checked before it
shipped.

This is a **single-VM** deploy — one machine running every service in
`docker-compose.prod.yml`. `CLAUDE.md` §10 rules out Kubernetes and multi-region
for exactly this project's size, and everything below is sized to match: one
Postgres, one Redis, one MinIO, `api`/`worker` scaled by running more
containers of the same image if that's ever actually measured to be
necessary (`CLAUDE.md` §4.5 — no scaling claim here that wasn't measured,
so none is made).

## What's in this repo for this

```
deploy/app.Dockerfile          the api + worker image (one image, two commands)
deploy/sandbox.Dockerfile      ADR-005's isolated training image (already existed)
deploy/Caddyfile               reverse proxy + automatic HTTPS
deploy/prometheus/*.yml        scrape configs (dev vs. prod — different targets)
deploy/grafana/                provisioned datasource + the starter dashboard
docker-compose.prod.yml        the whole stack
.env.prod.example              the environment template
```

## First-run checklist

### 1. Generate secrets

```sh
cp .env.prod.example .env.prod
```

Fill in `.env.prod`:

| Variable                 | How to generate it                                                        |
| ------------------------ | -------------------------------------------------------------------------- |
| `POSTGRES_PASSWORD`      | `openssl rand -base64 24`                                                   |
| `MINIO_ROOT_USER/PASSWORD` | `openssl rand -base64 24` (twice) — this doubles as `S3_ACCESS_KEY`/`S3_SECRET_KEY` for the app, since MinIO's root credentials are also its S3-compatible access key pair |
| `JWT_SECRET`             | `openssl rand -base64 48` — ADR-008 requires 32+ bytes; `Settings.jwt_secret` refuses anything shorter |
| `GRAFANA_ADMIN_PASSWORD` | `openssl rand -base64 24`                                                   |
| `DOMAIN`                 | A real hostname with a DNS **A record** already pointing at this host — leave blank for a local rehearsal (see step 4) |

None of these are committed anywhere. `.gitignore` excludes `.env.prod`
specifically (and every `.env.*` except the two `*.example` templates).

### 2. Build the sandbox image

Nothing in `docker-compose.prod.yml` builds this — the worker only ever
refers to it by tag (`SANDBOX_IMAGE`), the same as in dev, and ADR-005's
reproducibility claim ("same spec + same bytes + same image = same numbers")
is exactly why building it is a deliberate, visible step rather than
something that happens implicitly on `up`.

```sh
docker build -f deploy/sandbox.Dockerfile -t evidence-driven-ml-sandbox:dev .
```

For a real deploy, pin by digest rather than the floating `:dev` tag
(`config.py`'s own comment says so) and set `SANDBOX_IMAGE` in `.env.prod`
to that digest:

```sh
docker inspect --format='{{index .RepoDigests 0}}' evidence-driven-ml-sandbox:dev
```

### 3. Build the frontend

```sh
cd frontend && npm ci && npm run build && cd ..
```

`deploy/Caddyfile` serves `./frontend/dist` as the SPA's static files —
`docker-compose.prod.yml` bind-mounts that directory into the `caddy`
container read-only, so this step has to run before `caddy` starts, and
again after any frontend change.

### 4. Bring the stack up

```sh
docker compose -f docker-compose.prod.yml --env-file .env.prod up --build
```

What happens, in order: `postgres` and `minio` report healthy →
`migrate` runs `alembic upgrade head` and exits 0 → `api` and `worker`
start, both waiting on that exit code via
`depends_on: migrate: condition: service_completed_successfully` → `caddy`
starts and proxies to `api`.

Leave `DOMAIN` unset (or `localhost`) and this is a complete, honest
rehearsal of the production config on a laptop: Caddy serves `localhost`
with its own locally-trusted CA instead of asking Let's Encrypt for a
certificate no local machine could ever prove ownership of a domain for.

### 5. Verify

```sh
curl -k https://localhost/healthz     # -k: the local CA isn't in your trust store
curl -k https://localhost/readyz
```

`/readyz` checks Postgres (`app/api/routes/health.py`) — a 503 here with
everything "up" almost always means `migrate` never ran, or the
`DATABASE_URL` build from `.env.prod` doesn't match what `postgres` was
actually started with.

Then the golden path itself, through the reverse proxy: register, upload the
synthetic churn CSV, create an investigation, approve a plan, and watch
`docker compose -f docker-compose.prod.yml logs -f worker` for the same
`graph.skeptic` / `graph.decide` lines the test suite asserts on.

### 6. Look at the dashboard

```
http://<host>:3000    (Grafana; the docker-compose.yml dev stack exposes this
                        the same way — see that file's own GRAFANA_PORT)
```

The starter dashboard (`deploy/grafana/dashboards/evidence-driven-ml.json`)
is provisioned automatically — no manual "add a datasource" step. Grafana's
own port is **not** proxied by Caddy in this config; reaching it means
either an SSH tunnel or a firewall rule scoped to your own IP, never a public
listener, for the same reason `/metrics` is blocked at the edge (an
operational dashboard is not something to leave open to the internet).

## What this deliberately does not do

- **No autoscaling, no load balancer across multiple hosts.** One `api`
  container and one `worker` container. `CLAUDE.md` §10's "do not build"
  list rules out the infrastructure that would make either meaningful at
  this scale, and week 12's own load test (`loadtest/`,
  `docs/deploy/load-test-results.md`) is what a real scaling decision would
  be measured against, not guessed at.
- **No secrets manager.** `.env.prod` on the host, read by Compose. A real
  multi-operator deploy would want Vault or a cloud provider's secret store;
  a single-person deploy of this size would be paying for infrastructure
  that solves a coordination problem nobody here has.
- **No automated TLS renewal cron.** Caddy renews its own certificates
  automatically — this line exists only to say that "no cron job" here is a
  feature of the tool chosen, not a gap.
- **No CI/CD pipeline that deploys on push.** Out of scope for the same
  reason a live server is: it needs a real target host, real credentials to
  reach it, and a decision about rollback strategy that is a *later*
  problem, not a week-12 one.
