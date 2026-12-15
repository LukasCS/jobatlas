"""Reads the job postings and turns each one into the text that gets embedded."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "data" / "getonbrd-2026-12-11.jsonl"

COUNTRY = {
    "argentina": "AR", "canada": "CA", "chile": "CL", "colombia": "CO", "costa rica": "CR", "ecuador": "EC",
    "el salvador": "SV", "guatemala": "GT", "mexico": "MX", "peru": "PE", "united kingdom": "GB",
    "united states": "US", "uruguay": "UY",
}
REMOTE = {"remote": "remote", "fully remote": "remote", "hybrid": "hybrid", "onsite": "onsite"}
SENIORITY = {"junior": "junior", "semi senior": "mid", "senior": "senior", "lead": "lead", "expert": "lead"}


def country_code(value):
    if not value:
        return "??"
    v = value.strip()
    if len(v) == 2:
        return v.upper()
    return COUNTRY.get(v.lower(), "??")


def posting_text(row):
    """Title and the board's skill tags. The snapshot has no description texts."""
    return f"{row['title']}. {', '.join(row['tags'])}"


def load(path=SNAPSHOT):
    postings = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            row = json.loads(line)
            salary = row.get("salary") or None
            mid = None
            if salary and salary.get("currency") == "USD" and salary.get("period") == "month":
                lo, hi = salary.get("min"), salary.get("max")
                values = [v for v in (lo, hi) if v]
                mid = round(sum(values) / len(values)) if values else None
            postings.append({
                "id": n,
                "source_id": row["source_id"],
                "title": row["title"],
                "company": row.get("company") or "",
                "country": country_code(row.get("country")),
                "remote": REMOTE.get((row.get("remote") or "").lower(), "unknown"),
                "seniority": SENIORITY.get((row.get("seniority") or "").lower(), "unknown"),
                "salary_usd": mid,
                "tags": row["tags"],
                "published": (row.get("published_at") or "")[:10],
                "url": row["url"],
                "text": posting_text(row),
            })
    return postings
