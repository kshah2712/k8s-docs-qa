"""HTTP API.

    uvicorn app.api:app --port 8000
"""
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.answerer import Answerer
from app.factory import build_answerer
from app.llm import LLMError
from app.store import StoreError

log = logging.getLogger("api")
app = FastAPI(title="Kubernetes docs Q&A")


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    page: str
    section: str
    url: str


class Answer(BaseModel):
    refused: bool
    refusal_reason: str | None
    answer: str
    sources: list[Source]


@lru_cache
def get_answerer() -> Answerer:
    return build_answerer()


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(StoreError)
def store_failed(_: Request, exc: StoreError):
    log.error("database error: %s", exc)
    return error(503, "database_error", "The document index is unavailable. Has it been built?")


@app.exception_handler(LLMError)
def llm_failed(_: Request, exc: LLMError):
    log.error("llm error: %s", exc)
    return error(exc.status, "llm_error", str(exc))


@app.exception_handler(Exception)
def unexpected(_: Request, exc: Exception):
    log.exception("unhandled error", exc_info=exc)
    return error(500, "internal_error", "Something went wrong.")


@app.get("/health")
def health(answerer: Answerer = Depends(get_answerer)):
    try:
        chunks = answerer.retriever.collection.count()
    except Exception as exc:
        raise StoreError(str(exc)) from exc
    return {"status": "ok" if chunks else "empty", "chunks": chunks}


@app.post("/ask", response_model=Answer)
def ask(body: Question, answerer: Answerer = Depends(get_answerer)):
    return answerer.answer(body.question)
