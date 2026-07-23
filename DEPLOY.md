# Deploying a live demo

A live link gets far more engagement than a GitHub repo alone — recruiters and
LinkedIn connections can try it in 10 seconds instead of cloning and running it
locally. Both options below have free tiers.

## Option A: Streamlit Community Cloud (easiest — for the chat UI)

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click **New app**, pick your repo, set the main file path to `src/app.py`.
4. Under **Advanced settings → Secrets**, add your API key in TOML format:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
   (Streamlit injects these as environment variables — `python-dotenv` picks up
   real env vars automatically, no code changes needed.)
5. Deploy. You'll get a URL like `https://your-app.streamlit.app`.

Note: Streamlit Cloud's free tier is CPU-only with limited RAM — the embedding
model and reranker will load fine, but keep an eye on cold-start time (first
request after idling can take 30-60s while it re-downloads/loads models).

## Option B: Render (for the FastAPI backend)

1. Push this repo to GitHub.
2. Go to [render.com](https://render.com) → **New → Web Service** → connect your repo.
3. Environment: **Docker** (it'll pick up the included `Dockerfile` automatically).
4. Add environment variables under **Environment**: `GROQ_API_KEY` (or whichever
   provider you're using), and optionally `API_KEY` to require auth on the deployed API.
5. Deploy. You'll get a URL like `https://your-app.onrender.com` — test it with:
   ```bash
   curl https://your-app.onrender.com/health
   ```

Render's free tier spins down after inactivity, so the first request after a
while will be slow (cold start) — mention this if you link it publicly, so
people don't think it's broken.

## Recording a demo GIF

A short GIF at the top of the README and in a LinkedIn post outperforms a wall
of bullet points. Free tools:

- **Windows**: [ScreenToGif](https://www.screentogif.com/) — free, lightweight,
  records directly to GIF.
- **Mac**: `Cmd+Shift+5` to record, then convert the `.mov` at
  [ezgif.com/video-to-gif](https://ezgif.com/video-to-gif).
- **Any OS**: [Peek](https://github.com/phw/peek) (Linux) or [Kap](https://getkap.co/) (Mac).

What to capture (15-25 seconds is plenty):
1. Type a question into the Streamlit chat UI.
2. Let the streaming answer play out.
3. Expand the "Sources" section to show the citation.
4. If you have time, show a follow-up question working (memory in action).

Keep the GIF under ~5MB so it loads fast in a README — trim length or lower
frame rate in the export settings if it's too big.
