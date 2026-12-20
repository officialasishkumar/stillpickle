"""Minimal Hugging Face Hub client (anonymous, read-only)."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "stillpickle/0.1 (research; +https://github.com/officialasishkumar/stillpickle)"
API = "https://huggingface.co"


def get(url: str, headers: dict | None = None, tries: int = 6):
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
        try:
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(float(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1))
                continue
            raise
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("gave up: " + url)


def list_models(limit_total: int, expand=("siblings", "downloads", "library_name", "pipeline_tag", "createdAt", "lastModified", "gated", "tags")):
    q = [("sort", "downloads"), ("direction", "-1"), ("limit", "1000")] + [("expand[]", e) for e in expand]
    url = API + "/api/models?" + urllib.parse.urlencode(q)
    n = 0
    while url and n < limit_total:
        r = get(url)
        for m in json.load(r):
            yield m
            n += 1
            if n >= limit_total:
                return
        link = r.headers.get("Link") or ""
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None


def head_bytes(repo: str, path: str, n: int) -> bytes:
    url = f"{API}/{repo}/resolve/main/{urllib.parse.quote(path)}"
    return get(url, {"Range": f"bytes=0-{n - 1}"}).read()
