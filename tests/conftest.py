import hashlib
import re

import pytest

from app.config import Settings

PAGE_HTML = """<!doctype html><html><head><title>Probes</title></head><body>
<header>Site header</header><nav>Docs Blog Training</nav>
<div class="td-sidebar">Sidebar links</div>
<main><div class="td-content">
<div class="pageinfo deprecation-warning">You are viewing old docs</div>
<h1>Probes</h1>
<p>A <strong>probe</strong> is a diagnostic run by the kubelet.</p>
<h2 id="liveness">Liveness probe<a class="td-heading-self-link" href="#liveness">#</a></h2>
<div class="alert alert-info"><h4 class="alert-heading">Note:</h4><p>Use probes with care.</p></div>
<div class="highlight"><pre tabindex="0"><code class="language-yaml"><span>livenessProbe:</span>
  exec:
    command:
    - cat   # &lt;health&gt;

  periodSeconds: 5
</code></pre></div>
<ul><li>exec<ul><li>nested item</li></ul></li><li>httpGet</li></ul>
<table><tr><th>Field</th><th>Meaning</th></tr><tr><td>periodSeconds</td><td>How often</td></tr></table>
<ol><li>Create the Pod:<pre><code>kubectl apply -f pod.yaml
</code></pre></li></ol>
<h2 class="feedback--title">Feedback</h2><p class="feedback--prompt">Was this page helpful?</p>
<div class="td-page-meta__lastmod">Last modified yesterday</div>
</div></main><footer>Copyright footer</footer></body></html>"""


class FakeEmbedder:
    """Bag-of-words hashing, so tests need no model download."""
    name = "fake"

    def _vector(self, text):
        vector = [0.0] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]

    def documents(self, texts):
        return [self._vector(t) for t in texts]

    def query(self, text):
        return self._vector(text)


@pytest.fixture
def settings(tmp_path):
    urls = tmp_path / "urls.txt"
    urls.write_text("https://example.test/docs/probes/\n"
                    "https://example.test/docs/probes#liveness\n"
                    "https://example.test/docs/does-not-exist/\n")
    return Settings(urls_file=str(urls), data_dir=str(tmp_path / "data"), request_delay=0, llm_api_key="test")
