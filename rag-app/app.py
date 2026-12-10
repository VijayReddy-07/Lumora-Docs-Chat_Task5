import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import rag

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("OPENAI_API_KEY"):
        log.warning(
            "OPENAI_API_KEY is not set; using local document search"
        )
    else:
        try:
            log.info("Index ready with %s chunks", rag.ingest())
        except Exception:
            log.exception("Indexing failed at startup")
    yield


app = FastAPI(title="RAG Assistant", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


class Msg(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[Msg] = []


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat")
def chat(req: ChatRequest):
    try:
        if os.getenv("OPENAI_API_KEY") and rag.collection().count() == 0:
            rag.ingest()
        return rag.ask(req.message.strip(), [m.model_dump() for m in req.history])
    except Exception as e:
        log.exception("chat failed")
        return JSONResponse(
            status_code=500,
            content={"detail": "The AI service failed to respond. Please try again.", "error": type(e).__name__},
        )


@app.get("/")
def index():
    return FileResponse(Path("static/index.html"))
