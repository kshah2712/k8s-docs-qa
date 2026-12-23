import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.answerer import Answerer
from app.api import app, get_answerer
from app.llm import LLMClient, LLMError
from app.store import StoreError

CHUNK = {"id": "1", "text": "A probe is a diagnostic.", "score": 0.8, "title": "Probes",
         "section": "Liveness", "source_url": "https://example.test/p/#liveness"}


class Stub:
    def __init__(self, chunks=None, reply=None, error=None):
        self.chunks, self.reply, self.error, self.calls = chunks or [CHUNK], reply, error, 0

    def search(self, question):
        if isinstance(self.error, StoreError):
            raise self.error
        return self.chunks

    def complete(self, system, user):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def ask(stub, question="What is a probe?"):
    app.dependency_overrides[get_answerer] = lambda: Answerer(stub, stub, min_score=0.5)
    return TestClient(app, raise_server_exceptions=False).post("/ask", json={"question": question})


def reply(**values):
    return json.dumps({"answerable": True, "answer": "A diagnostic.", "sources": [1], **values})


def test_answer_has_sources():
    body = ask(Stub(reply=reply())).json()
    assert body["refused"] is False
    assert body["sources"][0]["section"] == "Liveness"


@pytest.mark.parametrize("values,reason", [
    ({"answerable": False}, "not_covered"),
    ({"sources": [99]}, "ungrounded_answer"),
])
def test_llm_refusals(values, reason):
    body = ask(Stub(reply=reply(**values))).json()
    assert body["refused"] is True and body["refusal_reason"] == reason


def test_low_score_refuses_without_calling_llm():
    stub = Stub(chunks=[{**CHUNK, "score": 0.1}])
    assert ask(stub).json()["refusal_reason"] == "no_relevant_content"
    assert stub.calls == 0


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_bad_input(question):
    assert ask(Stub(reply=reply()), question).status_code == 422


@pytest.mark.parametrize("stub,status", [
    (Stub(error=StoreError("down")), 503),
    (Stub(error=LLMError("timeout", 504)), 504),
    (Stub(reply="not json"), 502),
    (Stub(error=RuntimeError("boom")), 500),
])
def test_failures_return_clean_errors(stub, status):
    response = ask(stub)
    assert response.status_code == status
    assert "error" in response.json()


def test_llm_client_maps_http_failures(settings):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(LLMError):
        LLMClient(settings, client).complete("s", "u")
