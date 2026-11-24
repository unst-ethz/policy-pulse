# Security Council meeting records

On this page we collect all information concerning Security Council Meeting records. This contains: 

1. Where to get Security Council Meeting records
2. What information the Records contain (TODO)
3. Which other documents refer to SC Meeting records and how they do it (TODO)
4. How we plan on incorporating SC Meeting records (TODO)

# Where to get SC Meeting records

## Via Digitallibrary

1. Through the provided filters on the website. E.g. Body: “Security Council” and Resource Type: “Meeting Records” https://digitallibrary.un.org/search?cc=Security%20Council&ln=en&p=&f=&rm=&sf=year&so=d&rg=50&c=Security%20Council&c=&of=hb&fti=0&fct__1=Meeting%20Records&fti=0
2. Using a specific search. Example for year 80 (2025)  https://digitallibrary.un.org/search?cc=Security+Council&ln=en&p=191__c%3A80+AND+191__a%3AS%2FPV*&f=&action_search=Search&rm=&sf=year&so=d&rg=50&c=Security+Council&c=&of=hb&fti=0&fti=0

## Via the MARC Api

One can get the metadata about records also via an API, and then can subsequently download the pdfs of the respective records. 

### Important Links

- API Documentation: https://metadata.un.org/editor/api/
- Record Fields Documentation: https://www.un.org/depts/dhl/unbisref_manual/bd/introduction_new.htm
- Fetching PDFs from documents.un.org

### Example pipeline

```python
import re
from pathlib import Path
import pandas as pd
import requests

MARC_BIBS = "https://metadata.un.org/editor/api/marc/bibs/records"
ODS_ACCESS = "https://documents.un.org/api/symbol/access"
# The Council counts years since 1946: 80th year = 2025.
YEAR = 80  # 2025
PDF_DIR = Path("data") / f"sc_year{YEAR}" / "pdf"
PDF_DIR.mkdir(parents=True, exist_ok=True)

def marc_search(search: str, page_limit: int = 1000) -> list[dict]:
    """Every brief record a MARC bibs search matches."""
    records, start = [], 1
    while True:
        resp = requests.get(
            MARC_BIBS,
            params={
                "search": search,
                "subtype": "all",
                "format": "brief",
                "start": start,
                "limit": page_limit,
                "sort": "date",
                "direction": "desc",
            },
            timeout=120,
        )
        resp.raise_for_status()
        batch = resp.json()["data"]
        if not batch:
            return records
        records.extend(batch)
        start += len(batch)

def natural_key(symbol: str) -> list:
    """Sort key that orders PV.9800 before PV.9800(Resumption1)."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", symbol)]

def ods_pdf(symbol: str, lang: str = "en"):
    """The PDF of `symbol` from ODS, cached under PDF_DIR; None if ODS has none."""
    path = PDF_DIR / (symbol.replace("/", "_") + ".pdf")
    if path.exists():
        return path
    resp = requests.get(ODS_ACCESS, params={"s": symbol, "l": lang, "t": "pdf"}, timeout=120)
    resp.raise_for_status()
    if not resp.headers.get("content-type", "").startswith("application/pdf"):
        return None
    path.write_bytes(resp.content)
    return path

# Meeting records have the symbol pattern S/PV*
marc_records = marc_search(f"191__c:{YEAR} AND 191__a:S/PV*")
print(f"{len(marc_records)} meeting records")

meetings = (
    pd.DataFrame(
        {
            "undl_id": str(r["_id"]),
            "symbol": r["symbol"],
            "date": r["date"],
            "title": r["title"],
            "agendas": r["agendas"],
        }
        for r in marc_records
    )
    .sort_values("symbol", key=lambda s: s.map(natural_key))
    .reset_index(drop=True)
)

for symbol in meetings["symbol"].tail(5):
    print(symbol, ods_pdf(symbol))
```

# About Security Council Meeting records

- The library confirmed that we receive the Records usually a few weeks after the Meeting has taken place. Earlier it was even between 1-5 days. We can still use the transcripts from transcripts.un.org to have an temporary workaround