# Deploying IngredientsBuddy on AWS Lightsail

One Lightsail Ubuntu instance runs three containers (Postgres with pgvector, the app, Caddy) with
Docker Compose. Expect roughly $10-15 a month plus the OpenAI and Claude API usage you allow. Everything below
is done by you in your own accounts; nothing in this repository creates cloud resources.

## How it fits together

- **Caddy** is the only container that publishes ports (80 and 443). It gets and renews the TLS
  certificate for `IB_DOMAIN` by itself and forwards requests to the app.
- **Never publish the app's port (8000) directly**, in compose or in a firewall rule. The rate limiter
  keys on the first `X-Forwarded-For` entry. Caddy overwrites that header with the real client
  address (it discards one sent by the visitor and sets it from the connection). A visitor who could
  reach port 8000 would send any `X-Forwarded-For` they like and dodge the scan rate limit.
- **No client IPs are logged or stored.** uvicorn runs with `--no-access-log` and the Caddyfile has no
  `log` directive, so Caddy writes no access logs either. Do not add either back.
- **One uvicorn worker only.** The admin CSRF token lives in the process; a second worker would
  reject half of the admin form posts.
- The open-data zip lives in the `open-data` named volume (writable by the non-root app user), so
  the weekly export survives container rebuilds.

## 1. Create the instance

1. In Lightsail, create an instance: Linux/Unix, OS only, **Ubuntu 24.04**, a **US region**, the
   **2 GB memory** plan.
2. SSH in and add a 1 GB swap file (a safety net for the 2 GB box):

   ```sh
   sudo fallocate -l 1G /swapfile && sudo chmod 600 /swapfile
   sudo mkswap /swapfile && sudo swapon /swapfile
   echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
   ```

## 2. Static IP and DNS

1. Lightsail, Networking, create a **static IP** and attach it to the instance.
2. At your DNS provider add an `A` record for your domain pointing at that IP. Wait until
   `dig +short your.domain` shows it (Caddy cannot get a certificate before that).
3. Use an `A` record only, **no `AAAA` record**, unless you have confirmed that IPv6 client
   addresses reach the app: through Docker's IPv6 proxy every visitor can look like one address,
   which would turn the per-visitor scan rate limit into one shared limit.

## 3. Firewall

Lightsail, instance, Networking, IPv4 firewall:

- HTTP 80 and HTTPS 443: open to everyone (80 is needed for the certificate challenge and redirect).
- SSH 22: change from "Any IP address" to **your own IP only**.
- Add nothing else. In particular no custom rule for 8000 or 5432.

## 4. Automatic snapshots

Lightsail, instance, Snapshots tab, turn on **Automatic snapshots** (daily). The nightly database
dump (step 7) is written to disk, so each snapshot carries a consistent copy off the server and no
AWS keys ever live on it.

## 5. Install Docker and get the code

```sh
curl -fsSL https://get.docker.com | sudo sh
sudo mkdir -p /opt/ingredientsbuddy && sudo chown "$USER" /opt/ingredientsbuddy
```

Put the repository in `/opt/ingredientsbuddy` (the systemd units expect that path). The GitHub repo
is private, so either clone with a read-only deploy key, or copy it from your laptop:
`rsync -a --exclude .git --exclude .venv --exclude data --exclude .env --exclude deploy/.env --exclude .superpowers ./ ubuntu@your.domain:/opt/ingredientsbuddy/`.

Create the environment file **next to the compose file**, `deploy/.env`:

```sh
cd /opt/ingredientsbuddy
cp .env.example deploy/.env
nano deploy/.env        # fill in the values below
chmod 600 deploy/.env
```

| Variable | Value |
|---|---|
| `IB_DOMAIN` | your domain, e.g. `ingredients.example.com` |
| `IB_DB_PASSWORD` | output of `openssl rand -hex 24` |
| `IB_ADMIN_PASSWORD` | a long random password for `/admin` |
| `IB_OFF_USER_AGENT` | e.g. `IngredientsBuddy/0.1 (a contact address you choose)` |
| `IB_SITE_URL` | `https://your.domain` |
| `ANTHROPIC_API_KEY` | **required in production**: a key created for this site in the Claude Console. The site researches ingredients with `claude-haiku-5-5` (`IB_RESEARCH_MODEL`) |
| `OPENAI_API_KEY` | needed only for seeding (`ib seed`, `ib seed-estimate`), which also asks `gpt-6-luna` about every name: a key created for this site in the OpenAI dashboard. It can be removed once seeding is done |
| `IB_RESEARCH_CHECKS` | optional: `shadow` (the default) checks every research draft in code and traces the result; `retry` also retries a failing draft once with the failures, and sends one that still fails to the admin review list; `off` skips the checks |
| `IB_SCORE_REQUESTS_PER_DAY` | optional: how many "Score it anyway" requests one shopper can make per day (default 10). Requests wait on Admin > Score requests |
| `IB_ALLERGEN_CHECK_MODEL`, `IB_ALLERGEN_CHECK_MAX_SEARCHES`, `IB_ALLERGEN_CHECKS_PER_CLIENT_PER_DAY`, `IB_ALLERGEN_CHECKS_PER_DAY`, `IB_ALLERGEN_CHECK_DAILY_USD`, `IB_ALLERGEN_CHECK_REUSE_DAYS` | optional: the allergen web check's model (default `claude-haiku-5-5`), searches per check (5), checks per shopper per day (3), checks per day site-wide (30), its own daily dollar budget (2.00, separate from the scan research budget) and how long a finished check is reused (30 days) |
| `IB_SOURCE_CHECKS_PER_DAY` | leave unset: the ingredient source web check ("Check the web") is **off in production by default** (`compose.prod.yml` sets it to 0 unless `deploy/.env` does). Set it to a positive number (e.g. 30) in `deploy/.env` only after the gold-set eval in [benchmark/gold-sources/README.md](../benchmark/gold-sources/README.md) has been run and its report reviewed. Label sources need no web check and show either way |
| `IB_ORIGIN_CHECKS_PER_DAY` | leave unset: the origin web check ("Check where the ingredients come from") is **off by default** (0). Set it to a positive number in `deploy/.env` only after the gold-set eval in [benchmark/gold-origins/README.md](../benchmark/gold-origins/README.md) has been run and its report reviewed. The map, the Open Food Facts places and the typical growing regions need no web check and show either way |
| `IB_DRAFT_SECRET` | optional: a long random string (`openssl rand -hex 32`). Signs the label-photo drafts between reading and saving; without it a random secret is made at each start, so drafts in progress expire on restart |
| `IB_FDC_API_KEY` | optional: a free USDA FoodData Central key from api.data.gov. With it, barcodes Open Food Facts lacks (or lacks ingredients for) are looked up at USDA; without it, USDA is never called |
| `LANGSMITH_*` | optional: LangSmith tracing of every LLM call. Leave `LANGSMITH_TRACING=false` (the default) unless you want it; see [docs/langsmith-tracing.md](../docs/langsmith-tracing.md) |

Leave `IB_DATABASE_URL` as is; compose overrides it with the db container and `IB_DB_PASSWORD`. The
other `IB_*` settings in `.env.example` have sensible defaults and can stay as they are.

## 6. Start the stack

```sh
cd /opt/ingredientsbuddy
sudo docker compose -f deploy/compose.prod.yml up -d --build
sudo docker compose -f deploy/compose.prod.yml ps        # app should become "healthy"
curl -s https://your.domain/healthz                      # {"ok":true}
```

The app container applies database migrations on every start. From here on, `ib` below means:

```sh
alias ib='sudo docker compose -f deploy/compose.prod.yml exec -T app ib'
```

(Run it from `/opt/ingredientsbuddy`.)

### One-off data steps (run once after launch)

The scoring needs category averages, and the knowledge base starts empty. Nothing here needs the 7.7 GB
`food.parquet` on disk: DuckDB streams only the columns it needs over HTTPS (about 300 MB for the
category averages, about 166 MB for the seed list). Build and review everything **on your laptop**,
then copy the results to the server.

**a. Category averages (laptop).**

```sh
uv run ib build-categories --parquet https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet
```

This writes `data/category_averages.csv`; commit that file. (`--parquet` also accepts a local file.)

**b. Seed list (laptop).** Optional, for English additive names, add
`--additives-taxonomy https://static.openfoodfacts.org/data/taxonomies/additives.json`.

```sh
uv run ib build-seed-list --parquet https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet
```

This writes `data/seed_ingredients.csv` (top 2000 names; not committed).

**c. Seed and review locally.** Import the 500-name gold set first (free, no AI calls), so seeding
skips those names, then check the cost and seed. Every name is researched by `gpt-6-luna` and
`claude-haiku-5-5` together (about $0.0006 a name). Names the two disagree on are stored with a note
and listed under **Needs review** on `/admin/ingredients`; saving one as reviewed takes it off the list.

```sh
uv run ib import-gold
uv run ib seed-estimate        # not free: researches 25 names for real (about $0.02), then projects the cost
uv run ib seed --max-usd X     # X = the most you will spend; stops once spend reaches it
```

Then work through the **Needs review** list in the admin page, and export the result:

```sh
uv run ib export-kb --out data/kb.jsonl
```

**d. Load on the server.** The image and the rsync leave out `data/`, and `/app/data` is the `appdata`
volume, so copy both files over by hand: scp them to the server, then into the volume through the
running app container. Then load the category averages and the knowledge base:

```sh
scp data/category_averages.csv data/kb.jsonl you@your-server:/opt/ingredientsbuddy/
# on the server, from /opt/ingredientsbuddy:
for f in category_averages.csv kb.jsonl; do
  sudo docker compose -f deploy/compose.prod.yml cp $f app:/app/data/$f
  sudo docker compose -f deploy/compose.prod.yml exec -T -u root app chown ib:ib /app/data/$f
done
alias ibrun='sudo docker compose -f deploy/compose.prod.yml run --rm --no-deps app ib'
ibrun load-categories data/category_averages.csv
ibrun import-kb --path data/kb.jsonl
```

`import-kb` prints how many ingredients it inserted, updated and skipped, and how many aliases
conflicted. It never replaces a reviewed row with an AI row, never removes aliases, is safe to re-run
(a second run updates 0), and rescores the stored products when anything changed. Ingredients still
pending are not exported; the server researches them on demand.

## 7. Enable the timers

```sh
sudo cp deploy/systemd/ib-* /etc/systemd/system/
sudo chmod +x deploy/backup.sh
sudo systemctl daemon-reload
sudo systemctl enable --now ib-backup.timer ib-export.timer ib-refresh.timer
systemctl list-timers 'ib-*'
```

| Timer | When | What |
|---|---|---|
| `ib-backup` | nightly 03:00 | `pg_dump` to `/var/backups/ib/YYYY-MM-DD.sql.gz`, keeps 7 days |
| `ib-refresh` | nightly 03:30 | `ib retry-pending --limit 300` (the daily AI budget still caps spend), then `ib recheck-wanted` |
| `ib-export` | Sundays 04:00 | `ib export-open-data` (the zip served at `/open-data`) |

Run any of them now to test: `sudo systemctl start ib-backup.service`, then
`journalctl -u ib-backup.service -n 20`. Restore a dump with
`gunzip -c FILE.sql.gz | sudo docker compose -f deploy/compose.prod.yml exec -T db psql -U ib ingredientsbuddy`
into an empty database.

## 8. Spend limits and monitoring

1. In the **OpenAI dashboard** (and, while seeding, the **Claude Console**), set a **monthly spend
   limit** on the project or workspace that owns each API key. The app also stops researching when
   `IB_DAILY_AI_BUDGET_USD` (default $2) is used up.
2. Check cost monthly: **Lightsail, Account, Billing** for hosting, and the OpenAI and Claude
   **Usage** pages for API spend.

## Updating

```sh
cd /opt/ingredientsbuddy && git pull    # or rsync again
sudo docker compose -f deploy/compose.prod.yml up -d --build
ib rescore-all                          # after every update
```

Run `ib rescore-all` after every update, not only after a change to scoring/rules.yaml: it is free
(no AI or Open Food Facts calls). It rebuilds every stored result with the new rules and the new
allergen and parsing code, so `/recent` and cached pages show the change straight away (a stored
result is also rebuilt on its next view when the rules or `scan.RESULT_LOGIC_VERSION` change). A
product that fails is logged and skipped; the command prints how many were rescored.

Editing an ingredient that is already reviewed without ticking "Mark reviewed" again keeps its old
`reviewed_at`, so a later `import-kb` from the laptop may skip that row as unchanged: re-tick "Mark
reviewed" whenever you save an edit you want `import-kb` to carry.

## Testing the deployment files

`uv run pytest -m docker tests/test_deploy_smoke.py -v` builds the image and checks `/healthz`
through Caddy on your own machine. It needs Docker, uses throwaway values in `deploy/.env` (it
refuses to run if you have a real one) and uses host ports 80 and 443.

The file-mode test (`test_zip_is_world_readable`) is skipped on Windows. Run the whole suite on
Linux (WSL, or any Linux machine with the test database up) with `uv run pytest -W error`.

## Later: Bedrock

Moving the AI calls to Amazon Bedrock needs an EC2 instance with an IAM role. Lightsail cannot grant
Bedrock access without a long-lived AWS key stored on the server, which this setup avoids.
