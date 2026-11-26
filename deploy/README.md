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
| `OPENAI_API_KEY` | **required in production**: a key created for this site in the OpenAI dashboard. The site researches ingredients with `gpt-6-luna` (`IB_RESEARCH_MODEL`) |
| `ANTHROPIC_API_KEY` | needed only for seeding (`ib seed`, `ib seed-estimate`), which also asks `claude-haiku-5-5` about every name: a key created for this site in the Claude Console. It can be removed once seeding is done |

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

The scoring needs category averages, and the knowledge base starts empty. These steps use the Open
Food Facts Parquet export (several GB) and both API keys (OpenAI and Claude). The `/app/data` directory inside the
app container is the `appdata` volume, so these files survive restarts.

**a. Download the Parquet on the server.** The server's datacenter connection is much faster than
uploading several GB from home, and it avoids a copy step. The 2 GB plan has a 60 GB disk, so space
is fine.

```sh
sudo docker compose -f deploy/compose.prod.yml exec -T app python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet', '/app/data/food.parquet')"
```

Optional, for English additive names in the seed list: download
`https://static.openfoodfacts.org/data/taxonomies/additives.json` to `/app/data/additives.json` the
same way and add `--additives-taxonomy data/additives.json` to step c.

**b. Category averages.** The Parquet steps (b and the first line of c) run in a separate,
throwaway container (`run --rm`), never inside the live app: if DuckDB ran out of memory there it
could take the site down. DuckDB is capped at 512 MB and spills to `/app/data` on disk.

```sh
alias ibrun='sudo docker compose -f deploy/compose.prod.yml run --rm --no-deps app ib'
ibrun build-categories --parquet data/food.parquet  # writes data/category_averages.csv
ib load-categories data/category_averages.csv
```

**c. Gold set, seed list, then cost estimate.** The 500-name gold set is imported first (free, no
AI calls), so seeding skips those names. The gold file is not in the image; copy it in:

```sh
sudo docker compose -f deploy/compose.prod.yml cp benchmark/gold/gold.jsonl app:/app/data/gold.jsonl
sudo docker compose -f deploy/compose.prod.yml exec -T -u root app chown ib:ib /app/data/gold.jsonl
ib import-gold --path data/gold.jsonl                # prints how many were stored; a re-run stores 0
ibrun build-seed-list --parquet data/food.parquet   # writes data/seed_ingredients.csv (top 2000 names)
ib seed-estimate
```

`seed-estimate` is **not free**: it researches a sample of 25 names with both seeding models for real
(about $0.02) and projects the cost of the rest from that. Read the projected cost it prints, then
decide.

**d. Seed, only after reviewing the estimate.** Every name is researched by `gpt-6-luna` and
`claude-haiku-5-5` together (about $0.0006 a name). Names the two disagree on are stored with a note
and listed under **Needs review** on `/admin/ingredients`; saving one as reviewed takes it off the list.

```sh
ib seed --max-usd X        # X = the most you will spend; stops once spend reaches it
```

**e. Clean up** (frees several GB):
`sudo docker compose -f deploy/compose.prod.yml exec -T app rm data/food.parquet`.

If a Parquet step is still killed for memory (its container is capped at 768 MB like the app's),
run it on your laptop instead (`uv run ib build-categories --parquet ...`,
same commands) and copy the CSVs in with
`sudo docker compose -f deploy/compose.prod.yml cp data/category_averages.csv app:/app/data/`.
Copied files are owned by root; make them readable with
`sudo docker compose -f deploy/compose.prod.yml exec -T -u root app chown ib:ib /app/data/category_averages.csv`.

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
ib rescore-all                          # after any change to scoring/rules.yaml
```

`ib rescore-all` rebuilds every stored result with the new rules (no AI or Open Food Facts calls),
so `/recent` and cached pages show the new scores straight away. A product that fails is logged and
skipped; the command prints how many were rescored.

## Testing the deployment files

`uv run pytest -m docker tests/test_deploy_smoke.py -v` builds the image and checks `/healthz`
through Caddy on your own machine. It needs Docker, uses throwaway values in `deploy/.env` (it
refuses to run if you have a real one) and uses host ports 80 and 443.

The file-mode test (`test_zip_is_world_readable`) is skipped on Windows. Run the whole suite on
Linux (WSL, or any Linux machine with the test database up) with `uv run pytest -W error`.

## Later: Bedrock

Moving the AI calls to Amazon Bedrock needs an EC2 instance with an IAM role. Lightsail cannot grant
Bedrock access without a long-lived AWS key stored on the server, which this setup avoids.
