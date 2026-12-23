import json
from pathlib import Path

import httpx

from app.chunker import chunk_page
from app.cleaner import clean_html
from app.indexer import index
from app.retriever import Retriever
from app.scraper import scrape
from app.store import open_collection
from tests.conftest import PAGE_HTML, FakeEmbedder

CODE = "livenessProbe:\n  exec:\n    command:\n    - cat   # <health>\n\n  periodSeconds: 5\n"


def blocks(page):
    return [b for s in page["sections"] for b in s["blocks"]]


def test_cleaner_removes_clutter_and_keeps_code_exactly():
    page = clean_html(PAGE_HTML, "https://example.test/docs/probes/")
    everything = json.dumps(page)
    for clutter in ("Sidebar", "Site header", "Copyright footer", "helpful", "old docs", "Last modified", "Blog"):
        assert clutter not in everything
    code = [b["text"] for b in blocks(page) if b["type"] == "code"]
    assert code == [CODE, "kubectl apply -f pod.yaml\n"]
    kinds = {b["type"] for b in blocks(page)}
    assert {"text", "note", "list", "table", "code"} <= kinds
    assert page["sections"][1]["heading"] == "Liveness probe"
    assert "  - nested item" in everything


def test_chunker_never_splits_code():
    page = clean_html(PAGE_HTML, "https://example.test/docs/probes/")
    chunks = chunk_page(page, limit=40)  # far smaller than the code block
    assert sum(CODE in c["text"] for c in chunks) == 1
    assert all(c["text"].count("```") % 2 == 0 for c in chunks)
    assert any(c["metadata"]["source_url"].endswith("#liveness") for c in chunks)


def site(requests, html):
    def handler(request):
        requests.append(str(request.url))
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
        if "does-not-exist" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, text=html["value"])
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_scrape_and_index_are_idempotent_and_replace_changes(settings):
    requests, html = [], {"value": PAGE_HTML}
    manifest = scrape(settings, client=site(requests, html))
    assert len(manifest) == 2  # duplicate collapsed
    assert sorted(e["status"] for e in manifest.values()) == ["missing", "ok"]

    before = len(requests)
    scrape(settings, client=site(requests, html))
    assert len(requests) == before  # nothing refetched

    collection, embedder = open_collection(settings), FakeEmbedder()
    first = index(settings, embedder, collection)
    second = index(settings, embedder, collection)
    assert second["total_chunks"] == first["total_chunks"]
    assert second["indexed"] == 0 and second["unchanged"] == 1

    html["value"] = PAGE_HTML.replace("Use probes with care.", "Probes changed today.")
    scrape(settings, refresh=True, client=site(requests, html))
    third = index(settings, embedder, collection)
    documents = " ".join(collection.get()["documents"])
    assert "Probes changed today." in documents and "Use probes with care." not in documents
    assert third["total_chunks"] == first["total_chunks"]

    top = Retriever(collection, embedder, top_k=2).search("livenessProbe periodSeconds")
    assert top and Path(settings.data_dir, "chroma").exists()


def test_robots_disallow_is_respected(settings):
    Path(settings.urls_file).write_text("https://example.test/private/page/\n")
    requests = []
    manifest = scrape(settings, client=site(requests, {"value": PAGE_HTML}))
    assert requests == ["https://example.test/robots.txt"]
    assert "robots" in next(iter(manifest.values()))["error"]


def test_cleaner_keeps_index_links_and_every_tab():
    html = """<main><div class="td-content"><h1>Tasks</h1>
    <div class="section-index"><hr><h5><a href="/a/">Using kubectl</a></h5><p>Create Secrets.</p></div>
    <ul class="nav nav-tabs"><li>TabLabel</li></ul>
    <div class="tab-content"><div><pre><code>one</code></pre></div><div><pre><code>two</code></pre></div></div>
    <p>See <a href="/x/"><code>kubectl</code> docs</a> now.</p></div></main>"""
    page = clean_html(html, "https://example.test/tasks/")
    found = blocks(page)
    assert [b["text"] for b in found if b["type"] == "code"] == ["one", "two"]
    assert any(s["heading"] == "Using kubectl" for s in page["sections"])
    assert "TabLabel" not in str(found)
    assert found[-1]["text"] == "See kubectl docs now."
