"""
FastAPI server configuration and endpoints mapping for the Youtube-Scrapper
RAG interface.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import APIStatusError, RateLimitError
from pydantic import BaseModel, Field

from ytrag import config, link_mode
from ytrag.answer import answer as answer_question
from ytrag.answer import search_only
from ytrag.index import stats as index_stats
from ytrag.rate_limit import RateLimiter

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    from ytrag.embed import get_embedder

    print("Loading embedding model (first run downloads it)...", flush=True)
    embedder = get_embedder()
    print(f"Ready: {embedder.name} ({embedder.dim}-dim)", flush=True)
    yield


logger = logging.getLogger(__name__)

app = FastAPI(title="YT Lecture RAG", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


_limiter = RateLimiter(
    config.RATE_LIMIT_REQUESTS,
    config.RATE_LIMIT_OVERALL,
    config.RATE_LIMIT_WINDOW_SECONDS,
)


def _rate_limit(request: Request) -> None:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client = forwarded or (request.client.host if request.client else "unknown")

    if not _limiter.allow(client):
        raise HTTPException(
            status_code=429,
            detail=f"Slow down - max {config.RATE_LIMIT_REQUESTS} questions per "
            f"{config.RATE_LIMIT_WINDOW_SECONDS}s.",
        )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
    }


@app.get("/stats")
def stats():
    info = index_stats()
    info.pop("videos", None)
    return info


@app.post("/search")
def search(payload: AskRequest, request: Request):
    return search_only(payload.question, top_k=payload.top_k)


@app.post("/ask")
def ask(payload: AskRequest, request: Request):
    _rate_limit(request)
    try:
        return answer_question(payload.question, top_k=payload.top_k)
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. "
            "This is a provider limit, not a problem with your question - try again later.",
        ) from exc
    except APIStatusError as exc:
        raise HTTPException(
            status_code=502, detail=f"Language model error: {exc.status_code}"
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Request failed")
        raise HTTPException(
            status_code=500, detail="The request failed. Please try again."
        ) from exc


class LinkResolveRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class LinkTranscriptRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    start_sec: int = Field(default=0, ge=0, le=7200)
    duration_hint: int | None = Field(default=None, ge=1, le=7200)


class LinkAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    video_ids: list[str] = Field(min_length=1, max_length=link_mode.MAX_VIDEOS)


def _link_action(request, action, *args):
    try:
        link_mode.authorize(request.headers.get("X-Link-Access-Code", ""))
        _rate_limit(request)
        with link_mode.available_slot():
            return action(*args)
    except link_mode.LinkError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@app.get("/link/status")
def link_status():
    return {
        "enabled": link_mode.enabled(),
        "max_videos": link_mode.MAX_VIDEOS,
        "requires_access_code": link_mode.requires_access_code(),
    }


@app.post("/link/resolve")
def link_resolve(payload: LinkResolveRequest, request: Request):
    return _link_action(request, link_mode.resolve, payload.url)


@app.post("/link/transcript")
def link_transcript(payload: LinkTranscriptRequest, request: Request):
    return _link_action(
        request,
        link_mode.transcript,
        payload.video_id,
        payload.start_sec,
        payload.duration_hint,
    )


@app.post("/link/ask")
def link_ask(payload: LinkAskRequest, request: Request):
    return _link_action(request, link_mode.ask, payload.question, payload.video_ids)


@app.get("/meta")
def meta():
    from ytrag.transcribe import cached_video_ids, load_transcript

    ids = cached_video_ids()
    seconds = 0.0
    for vid in ids:
        data = load_transcript(vid)
        if data and data.get("segments"):
            seconds += data["segments"][-1]["end"]
    return {"lectures": len(ids), "hours": round(seconds / 3600, 1)}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
