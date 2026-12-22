# Creator League (standalone app)

A fantasy league scored on weekly views. Anyone can sign up, create a private league, and invite friends with a code.

- `server.js`: zero-dependency Node server (needs Node 22.5+). Accounts (email + password, scrypt), leagues, invite codes, a small document store in SQLite, and server-sent events for live updates.
- `public/index.html`: sign up / log in, my leagues, join with a code, create a league.
- `public/league.html` + `public/adapter.js`: the league game itself. `adapter.js` connects it to the server.
- `public/pool.json`: the 60-creator starting pool copied into every new league.

## Run locally

```
cd creator-league/app
node --no-warnings server.js        # http://localhost:3000
node --no-warnings test.js          # end-to-end test (needs playwright)
```

Data lives in `DATA_DIR` (default `./data`). Back that folder up.

## Put it on the internet

The app needs a host that keeps a disk between restarts (the SQLite file). Two easy ones:

**Fly.io** (cheap): install `flyctl`, then from this `app/` folder run `fly launch --no-deploy`, `fly volumes create league_data --size 1`, `fly deploy`. Edit the `app` name in `fly.toml` first.

**Render**: New → Blueprint → pick this repo; it reads `render.yaml` (paid plan, because of the disk).

Both serve HTTPS, which the login cookie needs.

## What it does and doesn't protect

- Only league members can read or write a league's data. Only the commissioner can change league settings or the creator pool.
- Managers' own lineup and roster rules are enforced by the page, not the server, so a member who knows what they are doing could edit another member's team. Fine for friends; tighten before running public leagues with strangers.
- No email sending, so there is no password reset yet.
- Weekly view numbers are still entered by the commissioner (or any manager if allowed); nothing is fetched automatically.
