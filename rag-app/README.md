# RAG-Powered AI App (Lumora Support Assistant)

FastAPI + Chroma + OpenAI. Chat UI with loading state, error banner, and a per-answer "Sources" panel that shows retrieved passages and similarity scores.

## How it works
1. `rag.py` splits `docs/*.md|txt` by heading, then into ~350-word chunks (60-word overlap), embeds with `text-embedding-3-small`, and stores them in a persistent Chroma collection (cosine).
2. Each question is embedded, the top 5 chunks are retrieved and injected into the prompt.
3. Prompt engineering: strict system prompt (answer only from context, inline `[n]` citations, "I don't know" rule, prompt-injection guard), two few-shot examples (one answer, one refusal), and structured JSON output (`answer`, `used_sources`, `confidence`).
4. Index builds automatically on first boot if empty; `python ingest.py` forces a rebuild.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your OPENAI_API_KEY in .env
uvicorn app:app --reload
```
Open http://localhost:8000

## Use your own documents
Delete the files in `docs/`, drop in your own `.md` / `.txt` files, edit the persona in `SYSTEM_PROMPT` and the few-shot examples in `rag.py`, update the example chips in `static/index.html`, then run `python ingest.py`.
(PDFs: convert to text first, or add `pypdf` and a loader in `load_chunks`.)

## Deploy on Render
1. Create a GitHub repo and push this folder (`.env` is git-ignored; confirm with `git status` before committing).
2. Render > New > Web Service > connect the repo (or use the Blueprint, which reads `render.yaml`).
3. Build: `pip install -r requirements.txt`; Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
4. Add `OPENAI_API_KEY` under Environment (and `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY` if using Claude).
5. Deploy, then test on the live URL.

## Test questions (sample docs)
- "How long do I hold the button to factory reset?" -> 12 seconds, amber pulses three times
- "How long is the warranty?" -> 27 months
- "What does Dawn mode do?" -> 0 to 80% over 25 minutes
- "Who won the 2022 World Cup?" -> should say it doesn't know / only handles Lumora

## Notes
- Free Render instances sleep when idle; open the URL a few minutes before submitting. The index rebuilds on each cold start (a few cents of embeddings at most).
- Never commit `.env`. If a key leaks, rotate it immediately.
