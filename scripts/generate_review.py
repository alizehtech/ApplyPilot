#!/usr/bin/env python3
"""Generate daily_review.md — a curated shortlist of scored jobs for manual approval.

This is the morning step of the review workflow:
    1. applypilot run discover
    2. applypilot run score
    3. python scripts/generate_review.py

It reads already-scored jobs from the DB, drops mechanical/CAD/industrial
false positives via the domain filter, and writes a markdown file split into
a FRESH section (posted within the last N hours, sorted by score) and a
BACKLOG section below it (everything older). You read it, mark "YES"
next to jobs you want, delete the rest, and save. scripts/process_approved.py
reads that file back.

Usage:
    venv/bin/python scripts/generate_review.py
    venv/bin/python scripts/generate_review.py --hours 24 --top 30 --min-score 7
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from applypilot.config import APP_DIR, ensure_dirs, load_env, load_profile  # noqa: E402
from applypilot.database import get_connection, init_db  # noqa: E402
from applypilot.scoring.domain_filter import is_offtopic  # noqa: E402

REVIEW_PATH = APP_DIR / "daily_review.md"

_PLATFORM_LABELS = {
    "linkedin": "LinkedIn",
    "indeed": "Indeed",
}

WORKDAY_MANUAL_TAG = "⚠️ MANUAL - Workday"


def is_workday(job: dict) -> bool:
    """Workday sites (TD, RBC, BMO, Sun Life, Scotiabank, Magna, etc.) run
    aggressive bot detection that reliably breaks full auto-apply — see
    apply_error history on any myworkdayjobs.com job. These get tailored
    automatically but are routed to manual submission instead of Playwright
    apply. myworkdaysite.com is Workday's separate "Recruiting Portal"
    domain (e.g. Magna) -- same product, same bot detection risk."""
    url = (job.get("application_url") or job.get("url") or "").lower()
    return "myworkdayjobs.com" in url or "myworkdaysite.com" in url or "workday.com" in url


def _platform_for(job: dict) -> str:
    if is_workday(job):
        return WORKDAY_MANUAL_TAG
    site = (job.get("site") or "").strip()
    label = _PLATFORM_LABELS.get(site.lower())
    if label:
        return label
    url = (job.get("application_url") or job.get("url") or "").lower()
    if "lever.co" in url:
        return f"Lever ({site})" if site else "Lever"
    if "greenhouse.io" in url:
        return f"Greenhouse ({site})" if site else "Greenhouse"
    return site.title() if site else "Direct"


_COMPANY_FALLBACK_RE = re.compile(
    r"\bat ([A-Z][\w&.'-]*(?:,?\s+[A-Z][\w&.'-]*){0,3})"
)
_WORKDAY_SUBDOMAIN_RE = re.compile(r"https?://([\w-]+)\.wd\d*\.myworkdayjobs\.com")


@lru_cache(maxsize=1)
def _own_employer_names() -> set[str]:
    """Company/school names likely to appear in the scorer's reasoning as the
    candidate's *own* background ("...SRE Co-op at PointClickCare...") rather
    than the posting's employer -- sourced from profile.json's resume_facts
    so this isn't tied to any one person's work history."""
    try:
        profile = load_profile()
    except FileNotFoundError:
        return set()
    facts = profile.get("resume_facts", {})
    names = set(facts.get("preserved_companies", []))
    school = facts.get("preserved_school")
    if school:
        names.add(school)
    return {n.lower() for n in names}


def _company_for(job: dict) -> str:
    """Prefer the stored company column; fall back to parsing the scorer's
    reasoning text (or Workday subdomain) for jobs discovered before the
    company column existed."""
    company = (job.get("company") or "").strip()
    if company:
        return company

    reasoning = job.get("score_reasoning") or ""
    matches = [m.rstrip(".,") for m in _COMPANY_FALLBACK_RE.findall(reasoning)]
    candidates = [m for m in matches if m.lower() not in _own_employer_names()]
    if candidates:
        return candidates[-1]

    url = job.get("application_url") or job.get("url") or ""
    wd_match = _WORKDAY_SUBDOMAIN_RE.search(url)
    if wd_match:
        return wd_match.group(1).replace("-", " ").title()

    return (job.get("site") or "Unknown").strip()


def _parse_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def hours_since_posted(job: dict, now: datetime) -> tuple[float | None, str]:
    """(hours, display label). Prefers posted_at (real posting date); falls
    back to discovered_at when the source doesn't provide one (e.g. smart-
    extract career-page scrapes). Returns (None, "?") if neither is parseable."""
    dt = _parse_dt(job.get("posted_at")) or _parse_dt(job.get("discovered_at"))
    if dt is None:
        return None, "?"
    hours = (now - dt).total_seconds() / 3600
    if hours < 1:
        label = "<1h"
    elif hours < 48:
        label = f"{int(hours)}h"
    else:
        label = f"{int(hours // 24)}d"
    return hours, label


def fetch_candidates(conn, min_score: int) -> list[dict]:
    """All scored, not-yet-applied jobs above min_score. No discovered_at
    cutoff -- freshness is handled by the FRESH/BACKLOG split at render time,
    not by silently excluding older candidates from the file entirely."""
    rows = conn.execute(
        """
        SELECT url, title, company, site, location, fit_score, score_reasoning,
               application_url, discovered_at, posted_at, full_description
        FROM jobs
        WHERE fit_score >= ?
          AND applied_at IS NULL
          AND tailored_resume_path IS NULL
          AND (apply_status IS NULL OR apply_status NOT IN ('applied', 'manual', 'applied_manually'))
        ORDER BY fit_score DESC, discovered_at DESC
        """,
        (min_score,),
    ).fetchall()
    return [dict(r) for r in rows]


def _render_table(lines: list[str], rows: list[tuple[dict, float | None, str]]) -> None:
    if not rows:
        lines.append("_None._")
        lines.append("")
        return
    lines.append("| ✅ | Posted | Score | Company | Title | Platform | URL |")
    lines.append("|---|---|---|---|---|---|---|")
    for job, _hrs, label in rows:
        company = _company_for(job).replace("|", "/")
        title = (job.get("title") or "").replace("|", "/")
        platform = _platform_for(job).replace("|", "/")
        url = job.get("application_url") or job["url"]
        lines.append(
            f"|  | {label} | {job['fit_score']} | {company} | {title} | {platform} | {url} |"
        )
    lines.append("")


def build_markdown(fresh: list[tuple[dict, float | None, str]],
                    backlog: list[tuple[dict, float | None, str]],
                    generated_at: datetime, filtered_count: int,
                    fresh_hours: int, total_candidates: int) -> str:
    lines: list[str] = []
    lines.append("# Daily Job Review")
    lines.append("")
    lines.append(f"Generated: {generated_at.strftime('%Y-%m-%d %H:%M %Z')}")
    lines.append(
        f"Shown: {len(fresh) + len(backlog)} of {total_candidates} candidates  |  "
        f"Fresh (< {fresh_hours}h): {len(fresh)}  |  Backlog: {len(backlog)}  |  "
        f"Filtered out (domain mismatch): {filtered_count}"
    )
    lines.append("")
    lines.append(
        "**How to approve:** put `YES` in the first column of any row you want applied to. "
        "Leave blank or delete the row to skip it. Save the file when done."
    )
    lines.append("")

    lines.append(f"## 🆕 FRESH (< {fresh_hours}h)")
    lines.append("")
    _render_table(lines, fresh)

    lines.append("## 📋 BACKLOG")
    lines.append("")
    _render_table(lines, backlog)

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=24,
                         help="Freshness threshold (hours since posted) for the FRESH section.")
    parser.add_argument("--top", type=int, default=30,
                         help="Max jobs to include, fresh jobs prioritized before backlog fills remaining slots.")
    parser.add_argument("--min-score", type=int, default=7, help="Minimum fit_score to include.")
    parser.add_argument("--output", type=Path, default=None, help="Override output path.")
    args = parser.parse_args()

    load_env()
    ensure_dirs()
    init_db()

    conn = get_connection()
    candidates = fetch_candidates(conn, args.min_score)

    kept: list[dict] = []
    filtered_count = 0
    for j in candidates:
        if is_offtopic(j.get("title"), j.get("full_description")):
            filtered_count += 1
            continue
        kept.append(j)

    now = datetime.now(timezone.utc)
    annotated = [(j, *hours_since_posted(j, now)) for j in kept]
    is_fresh = lambda t: t[1] is not None and t[1] <= args.hours  # noqa: E731

    fresh_all = sorted((t for t in annotated if is_fresh(t)), key=lambda t: -t[0]["fit_score"])
    backlog_all = sorted((t for t in annotated if not is_fresh(t)), key=lambda t: -t[0]["fit_score"])

    # Fresh jobs always get shown in full (that's the whole point); backlog
    # only fills whatever's left of --top.
    fresh = fresh_all[: args.top]
    backlog = backlog_all[: max(0, args.top - len(fresh))]

    output_path = args.output or REVIEW_PATH
    markdown = build_markdown(
        fresh, backlog, now, filtered_count, args.hours, len(candidates)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")

    print(f"Wrote {len(fresh) + len(backlog)} jobs to {output_path}")
    print(f"  Candidates: {len(candidates)}  |  Filtered (domain mismatch): {filtered_count}")
    print(f"  Fresh (< {args.hours}h): {len(fresh)} shown / {len(fresh_all)} total  |  "
          f"Backlog: {len(backlog)} shown / {len(backlog_all)} total")


if __name__ == "__main__":
    main()
