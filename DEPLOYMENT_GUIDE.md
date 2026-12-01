# Deploy InsightX

InsightX stores user accounts and history in a SQLite file (`insightx.sqlite3`). The file must live on **persistent storage**, otherwise accounts disappear whenever the server restarts. Streamlit Community Cloud has no persistent disk, so use a host that offers one.

## Option A: Docker on any host with a persistent volume (recommended)

Works on Render, Railway, Fly.io, a VPS, and similar platforms.

```bash
docker build -t insightx .
docker run -d -p 8501:8501 -v insightx-data:/data --restart unless-stopped insightx
```

- The database is kept in `/data` (set by `INSIGHTX_DATA_DIR`). Mount a persistent volume or disk there on your platform.
- Put the app behind HTTPS (most platforms do this automatically; on a VPS use Caddy or nginx with a Let's Encrypt certificate). Never serve a login page over plain HTTP.
- Back up the `/data` volume regularly.
- Run a single instance; SQLite is not designed for multiple app servers writing at once.

## Option B: Run on a server without Docker

```bash
pip install -r requirements.txt
INSIGHTX_DATA_DIR=/var/lib/insightx streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Run it under a process manager such as systemd and place HTTPS in front of it.

## Before launch checklist

- HTTPS enabled and the persistent data location confirmed.
- Create a test account, log out, restart the app, and confirm you can still log in.
- Keep `.streamlit/config.toml` as shipped (XSRF protection on, toolbar minimised, upload limit 50 MB).

## Good to know

- Users stay signed in for the life of the browser tab; refreshing the page signs them out.
- Password reset by email is not included; add an email service if you need it.
- The analyst is rule-based and needs no API key.
