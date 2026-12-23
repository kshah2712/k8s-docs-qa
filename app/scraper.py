"""Polite, cached fetching of the pages in urls.txt.

    python -m app.scraper            # fetch only pages we don't have yet
    python -m app.scraper --refresh  # revalidate with ETag / Last-Modified
"""
import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

from app.cleaner import clean_html
from app.config import Settings

log = logging.getLogger("scraper")


def normalize_url(url: str) -> str:
    """Drop #fragment and ?query and force a trailing slash, so duplicates collapse."""
    parts = urlsplit(url.strip())
    path = parts.path or "/"
    if not path.endswith("/") and "." not in path.rsplit("/", 1)[-1]:
        path += "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


def read_urls(path: str) -> list[str]:
    urls = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        url = normalize_url(line)
        if url in urls:
            log.info("skipping duplicate: %s", line)
        else:
            urls.append(url)
    return urls


def slug(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


class Fetcher:
    def __init__(self, client: httpx.Client, settings: Settings):
        self.client = client
        self.settings = settings
        self.robots: dict[str, RobotFileParser] = {}
        self.last_request = 0.0

    def _get(self, url: str, headers: dict | None = None, delay: float | None = None) -> httpx.Response:
        delay = self.settings.request_delay if delay is None else delay
        wait = self.last_request + delay - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return self.client.get(url, headers=headers or {})
        finally:
            self.last_request = time.monotonic()

    def _robots_for(self, url: str) -> RobotFileParser:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            parser = RobotFileParser()
            response = self._get(origin + "/robots.txt")
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
            elif 400 <= response.status_code < 500 and response.status_code != 429:
                parser.parse([])  # no robots.txt: everything is allowed
            else:
                # Server trouble: don't guess that crawling is allowed.
                raise httpx.HTTPError(f"robots.txt returned {response.status_code}")
            self.robots[origin] = parser
        return self.robots[origin]

    def fetch(self, url: str, headers: dict | None = None) -> tuple[httpx.Response, str]:
        """GET with robots.txt checked on every redirect hop. Returns (response, final_url)."""
        for _ in range(5):
            robots = self._robots_for(url)
            agent = self.settings.user_agent
            if not robots.can_fetch(agent, url):
                raise PermissionError("disallowed by robots.txt")
            delay = max(self.settings.request_delay, float(robots.crawl_delay(agent) or 0))
            response = self._get(url, headers, delay)
            if response.status_code in (301, 302, 303, 307, 308):
                target = urljoin(url, response.headers["location"])
                if urlsplit(target).netloc != urlsplit(url).netloc:
                    raise PermissionError(f"redirects off-site to {target}")
                url = target
                continue
            return response, url
        raise httpx.HTTPError("too many redirects")


def scrape(settings: Settings, refresh: bool = False, client: httpx.Client | None = None) -> dict:
    """Fetch, clean and save every page. Returns the manifest {url: status info}."""
    data = Path(settings.data_dir)
    raw_dir, page_dir = data / "raw", data / "pages"
    raw_dir.mkdir(parents=True, exist_ok=True)
    page_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest: dict = {}

    client = client or httpx.Client(timeout=30, headers={"User-Agent": settings.user_agent})
    fetcher = Fetcher(client, settings)

    for url in read_urls(settings.urls_file):
        raw_path = raw_dir / f"{slug(url)}.html"
        page_path = page_dir / f"{slug(url)}.json"
        entry = dict(old.get(url, {}))
        try:
            cached = raw_path.exists()
            if not refresh and entry.get("status") == "missing":
                log.info("known broken, not refetching: %s", url)
            elif refresh or not cached:
                headers = {}
                if cached and entry.get("etag"):
                    headers["If-None-Match"] = entry["etag"]
                if cached and entry.get("last_modified"):
                    headers["If-Modified-Since"] = entry["last_modified"]
                response, final_url = fetcher.fetch(url, headers)
                if response.status_code == 304:
                    log.info("unchanged: %s", url)
                elif response.status_code == 200:
                    raw_path.write_bytes(response.content)
                    entry = {"status": "ok", "final_url": final_url,
                             "etag": response.headers.get("etag"),
                             "last_modified": response.headers.get("last-modified")}
                    log.info("fetched: %s", url)
                elif response.status_code in (404, 410):
                    log.warning("broken link (%s): %s", response.status_code, url)
                    entry = {"status": "missing", "error": f"HTTP {response.status_code}"}
                    raw_path.unlink(missing_ok=True)
                    page_path.unlink(missing_ok=True)
                else:
                    raise httpx.HTTPError(f"HTTP {response.status_code}")
            else:
                log.info("cached: %s", url)

            if raw_path.exists():
                # Re-cleaning from the cache is free, so cleaner changes apply without refetching.
                page = clean_html(raw_path.read_bytes(), entry.get("final_url") or url)
                page["url"] = url
                page_path.write_text(json.dumps(page, indent=2, ensure_ascii=False), encoding="utf-8")
                entry["status"] = "ok"
                entry.pop("error", None)
        except (httpx.HTTPError, PermissionError, ValueError) as exc:
            # Temporary failure: keep whatever we already had.
            log.error("failed: %s (%s)", url, exc)
            entry["error"] = str(exc)
            entry.setdefault("status", "error")
        manifest[url] = entry

    # Drop cleaned files for URLs that were removed from urls.txt.
    keep = {f"{slug(url)}.json" for url in manifest}
    for path in page_dir.glob("*.json"):
        if path.name not in keep:
            path.unlink()

    manifest_path.write_text(json.dumps(manifest, indent=2))
    ok = sum(1 for e in manifest.values() if e.get("status") == "ok")
    log.info("done: %d pages ok, %d failed", ok, len(manifest) - ok)
    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="revalidate cached pages")
    scrape(Settings(), refresh=parser.parse_args().refresh)
