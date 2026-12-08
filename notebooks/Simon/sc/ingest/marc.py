"""Client for the UN library MARC API and the ODS document service."""

from __future__ import annotations

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MARC_BIBS = "https://metadata.un.org/editor/api/marc/bibs/records"
ODS_ACCESS = "https://documents.un.org/api/symbol/access"


def make_session() -> requests.Session:
    """Returns an HTTP session that retries with backoff on 429 and 5xx."""
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)  # fmt: skip
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def marc_search(session: requests.Session, search: str, page_limit: int = 1000) -> list[dict]:
    """Returns every brief record that a MARC bibs search matches (all pages)."""
    records, start = [], 1
    while True:
        params = {"search": search, "subtype": "all", "format": "brief", "start": start,
                  "limit": page_limit, "sort": "date", "direction": "desc"}  # fmt: skip
        resp = session.get(MARC_BIBS, params=params, timeout=120)
        resp.raise_for_status()
        batch = resp.json()["data"]
        if not batch:
            return records
        records.extend(batch)
        start += len(batch)
