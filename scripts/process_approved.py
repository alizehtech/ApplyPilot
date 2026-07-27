#!/usr/bin/env python3
"""Process approved jobs from daily_review.md — tailor, cover letter, apply.

This is the evening step of the review workflow. It ONLY touches jobs marked
"YES" in daily_review.md — nothing in this pipeline auto-applies to a job
that wasn't explicitly approved in that file. That's the core safety rule
this script exists to enforce.

    1. Parse daily_review.md for rows with YES in the first column.
    2. Tailor a resume + cover letter for each approved job (skips jobs
       that already have one, e.g. from a re-run).
    3. Launch Chrome + Claude Code to submit the application for each job
       that now has a tailored resume.
    4. Append results to applied_log.md.

Usage:
    venv/bin/python scripts/process_approved.py                  # tailor + cover + apply
    venv/bin/python scripts/process_approved.py --skip-apply      # tailor + cover only
    venv/bin/python scripts/process_approved.py --dry-run         # apply stage won't click Submit
    venv/bin/python scripts/process_approved.py --review-file /path/to/file.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from applypilot.config import (  # noqa: E402
    APP_DIR, RESUME_PATH, TAILORED_DIR, COVER_LETTER_DIR, WORKDAY_MANUAL_DIR,
    ensure_dirs, load_env, load_profile,
)
from applypilot.database import get_connection, init_db  # noqa: E402
from applypilot.scoring.tailor import tailor_resume  # noqa: E402
from applypilot.scoring.cover_letter import generate_cover_letter  # noqa: E402
from generate_review import is_workday  # noqa: E402

REVIEW_PATH = APP_DIR / "daily_review.md"
APPLIED_LOG_PATH = APP_DIR / "applied_log.md"

_SUCCESS_STATUSES = {"approved", "approved_with_judge_warning"}


# ---------------------------------------------------------------------------
# Step 1: parse approved URLs out of the review markdown
# ---------------------------------------------------------------------------

def parse_approved_urls(review_path: Path) -> list[str]:
    """Read daily_review.md and return URLs from rows marked YES.

    Table rows look like: | YES | Posted | Score | Company | Title | Platform | URL |
    A row counts as approved if the first cell (trimmed) is a non-empty
    "yes"-like marker (yes/y/x/✅ — case-insensitive).
    """
    if not review_path.exists():
        raise FileNotFoundError(f"Review file not found: {review_path}")

    approve_markers = {"yes", "y", "x", "✅"}
    urls: list[str] = []

    for line in review_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 7:
            continue
        marker, rest = cells[0], cells[1:]
        if marker.lower() not in approve_markers:
            continue
        # Skip the header row (its own "✅" cell matches approve_markers) and
        # the "|---|---|..." separator row -- both fail this URL check since
        # neither has a real link in the last cell.
        url = rest[-1].strip()
        if url.startswith("http"):
            urls.append(url)

    # Preserve order, drop duplicates
    seen: set[str] = set()
    ordered: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered


# ---------------------------------------------------------------------------
# Step 2: tailor resume + cover letter for one approved job
# ---------------------------------------------------------------------------

def _safe_prefix(job: dict) -> str:
    safe_title = re.sub(r"[^\w\s-]", "", job["title"])[:50].strip().replace(" ", "_")
    safe_site = re.sub(r"[^\w\s-]", "", job["site"] or "job")[:20].strip().replace(" ", "_")
    return f"{safe_site}_{safe_title}"


def tailor_and_cover(conn, job: dict, profile: dict, resume_text: str,
                     validation_mode: str = "normal") -> dict:
    """Generate (or reuse) a tailored resume + cover letter for one job.

    Mirrors the persistence logic in scoring/tailor.py::run_tailoring and
    scoring/cover_letter.py::run_cover_letters, but scoped to a single job
    since these jobs were hand-picked rather than pulled by min_score.
    """
    url = job["url"]
    now = datetime.now(timezone.utc).isoformat()
    workday = is_workday(job)
    result = {
        "url": url, "title": job["title"], "tailored": False, "cover": False,
        "error": None, "workday": workday,
    }

    prefix = _safe_prefix(job)
    resume_dir = WORKDAY_MANUAL_DIR if workday else TAILORED_DIR
    cover_dir = WORKDAY_MANUAL_DIR if workday else COVER_LETTER_DIR

    # --- Tailored resume ---
    if job.get("tailored_resume_path"):
        result["tailored"] = True
        print(f"  [skip] Already tailored: {job['title'][:50]}")
    else:
        try:
            tailored, report = tailor_resume(resume_text, job, profile, validation_mode=validation_mode)
            txt_path = resume_dir / f"{prefix}.txt"
            txt_path.write_text(tailored, encoding="utf-8")
            (resume_dir / f"{prefix}_REPORT.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            if report["status"] in _SUCCESS_STATUSES:
                pdf_path = None
                try:
                    from applypilot.scoring.pdf import convert_to_pdf
                    pdf_path = str(convert_to_pdf(txt_path))
                except Exception:
                    pass
                conn.execute(
                    "UPDATE jobs SET tailored_resume_path=?, tailored_at=?, "
                    "tailor_attempts=COALESCE(tailor_attempts,0)+1 WHERE url=?",
                    (str(txt_path), now, url),
                )
                conn.commit()
                job["tailored_resume_path"] = str(txt_path)
                result["tailored"] = True
                print(f"  [ok] Tailored ({report['status']}): {job['title'][:50]}")
            else:
                conn.execute(
                    "UPDATE jobs SET tailor_attempts=COALESCE(tailor_attempts,0)+1 WHERE url=?",
                    (url,),
                )
                conn.commit()
                result["error"] = f"tailor_{report['status']}"
                print(f"  [FAIL] Tailoring {report['status']}: {job['title'][:50]}")
                return result  # No point writing a cover letter without a resume
        except Exception as e:
            result["error"] = f"tailor_exception: {e}"
            print(f"  [ERROR] Tailoring crashed: {job['title'][:50]} -- {e}")
            return result

    # --- Cover letter ---
    if job.get("cover_letter_path"):
        result["cover"] = True
        print(f"  [skip] Already has cover letter: {job['title'][:50]}")
    else:
        try:
            letter = generate_cover_letter(resume_text, job, profile, validation_mode=validation_mode)
            cl_path = cover_dir / f"{prefix}_CL.txt"
            cl_path.write_text(letter, encoding="utf-8")
            try:
                from applypilot.scoring.pdf import convert_to_pdf
                convert_to_pdf(cl_path)
            except Exception:
                pass
            conn.execute(
                "UPDATE jobs SET cover_letter_path=?, cover_letter_at=?, "
                "cover_attempts=COALESCE(cover_attempts,0)+1 WHERE url=?",
                (str(cl_path), now, url),
            )
            conn.commit()
            result["cover"] = True
            print(f"  [ok] Cover letter: {job['title'][:50]}")
        except Exception as e:
            conn.execute(
                "UPDATE jobs SET cover_attempts=COALESCE(cover_attempts,0)+1 WHERE url=?",
                (url,),
            )
            conn.commit()
            result["error"] = f"cover_exception: {e}"
            print(f"  [ERROR] Cover letter crashed: {job['title'][:50]} -- {e}")

    if workday and result["tailored"] and result["cover"]:
        # Route to manual submission instead of the apply queue — Workday's bot
        # detection breaks Playwright apply (see TD/Sun Life: honeypot fields,
        # decoy overlay buttons, 403s on the job API). 'manual' also excludes
        # this job from future daily_review.md runs (see fetch_candidates).
        conn.execute("UPDATE jobs SET apply_status='manual' WHERE url=?", (url,))
        conn.commit()
        print(f"  [manual] Saved to {WORKDAY_MANUAL_DIR} — apply by hand: {job['title'][:50]}")

    return result


# ---------------------------------------------------------------------------
# Step 3: apply — only for approved jobs that now have a tailored resume
# ---------------------------------------------------------------------------

def apply_to_approved(urls: list[str], model: str = "sonnet", headless: bool = False,
                      dry_run: bool = False) -> list[dict]:
    """Sequentially apply to each approved+tailored job via the existing
    single-job apply flow (same code path as `applypilot apply --url`)."""
    from applypilot.apply import chrome
    from applypilot.apply.launcher import acquire_job, run_job, mark_result, release_lock
    from applypilot.apply.dashboard import init_worker
    from applypilot.apply.chrome import BASE_CDP_PORT

    init_worker(0)
    results: list[dict] = []
    port = BASE_CDP_PORT

    for url in urls:
        job = acquire_job(target_url=url, worker_id=0)
        if not job:
            print(f"  [skip] Not ready to apply (no tailored resume, or already applied): {url}")
            continue
        if not job.get("tailored_resume_path"):
            print(f"  [skip] No tailored resume: {job['title'][:50]}")
            release_lock(url)
            continue

        print(f"  Applying: {job['title'][:50]} @ {job.get('site', '')}")
        chrome_proc = None
        try:
            chrome_proc = chrome.launch_chrome(0, port=port, headless=headless)
            status, duration_ms = run_job(job, port=port, worker_id=0, model=model, dry_run=dry_run)

            if status == "skipped":
                release_lock(url)
                results.append({"url": url, "title": job["title"], "site": job.get("site"), "status": "skipped"})
                continue

            if status == "applied":
                mark_result(url, "applied", duration_ms=duration_ms)
            else:
                reason = status.split(":", 1)[-1] if ":" in status else status
                mark_result(url, "failed", reason, duration_ms=duration_ms)

            results.append({"url": url, "title": job["title"], "site": job.get("site"), "status": status})
        except Exception as e:
            release_lock(url)
            results.append({"url": url, "title": job["title"], "site": job.get("site"), "status": f"error:{e}"})
        finally:
            if chrome_proc:
                chrome.cleanup_worker(0, chrome_proc)

    return results


# ---------------------------------------------------------------------------
# Step 4: log
# ---------------------------------------------------------------------------

def append_applied_log(tailor_results: list[dict], apply_results: list[dict]) -> None:
    now = datetime.now(timezone.utc)
    lines = [f"\n## {now.strftime('%Y-%m-%d %H:%M UTC')}", ""]

    apply_by_url = {r["url"]: r for r in apply_results}

    for r in tailor_results:
        apply_r = apply_by_url.get(r["url"])
        if apply_r:
            apply_status = apply_r["status"]
        elif r.get("workday"):
            apply_status = "manual (Workday)"
        else:
            apply_status = "not attempted"
        lines.append(
            f"- **{r['title']}** — tailor: {'ok' if r['tailored'] else 'FAILED'}, "
            f"cover: {'ok' if r['cover'] else 'FAILED'}, apply: {apply_status}"
            f"{' — ' + r['error'] if r.get('error') else ''}"
        )
        lines.append(f"  {r['url']}")

    with open(APPLIED_LOG_PATH, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nLogged results to {APPLIED_LOG_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-file", type=Path, default=REVIEW_PATH)
    parser.add_argument("--validation", default="normal", choices=["strict", "normal", "lenient"])
    parser.add_argument("--model", default="sonnet", help="Claude model for the apply stage.")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Apply stage won't click Submit.")
    parser.add_argument("--skip-apply", action="store_true", help="Only tailor + generate cover letters.")
    args = parser.parse_args()

    load_env()
    ensure_dirs()
    init_db()

    approved_urls = parse_approved_urls(args.review_file)
    if not approved_urls:
        print(f"No approved (YES) rows found in {args.review_file}. Nothing to do.")
        return

    print(f"Found {len(approved_urls)} approved job(s) in {args.review_file}")

    conn = get_connection()
    profile = load_profile()
    resume_text = RESUME_PATH.read_text(encoding="utf-8")
    TAILORED_DIR.mkdir(parents=True, exist_ok=True)
    COVER_LETTER_DIR.mkdir(parents=True, exist_ok=True)
    WORKDAY_MANUAL_DIR.mkdir(parents=True, exist_ok=True)

    print("\n== Tailoring + cover letters ==")
    tailor_results: list[dict] = []
    for url in approved_urls:
        row = conn.execute("SELECT * FROM jobs WHERE url = ?", (url,)).fetchone()
        if not row:
            print(f"  [skip] Not found in DB: {url}")
            continue
        job = dict(row)
        if not job.get("full_description"):
            print(f"  [skip] No full description (enrichment incomplete): {job['title'][:50]}")
            continue
        tailor_results.append(tailor_and_cover(conn, job, profile, resume_text, args.validation))
        time.sleep(0.5)  # gentle LLM rate-limit spacing

    manual_results = [r for r in tailor_results if r["workday"]]
    ready_urls = [
        r["url"] for r in tailor_results if r["tailored"] and r["cover"] and not r["workday"]
    ]
    print(f"\n{len(ready_urls)}/{len(tailor_results)} job(s) ready for auto-apply.")
    if manual_results:
        print(f"{len(manual_results)} Workday job(s) tailored and saved to "
              f"{WORKDAY_MANUAL_DIR} — apply manually, auto-apply skipped.")

    apply_results: list[dict] = []
    if args.skip_apply:
        print("--skip-apply set: not launching auto-apply.")
    elif ready_urls:
        print("\n== Applying ==")
        apply_results = apply_to_approved(
            ready_urls, model=args.model, headless=args.headless, dry_run=args.dry_run
        )

    append_applied_log(tailor_results, apply_results)

    applied = sum(1 for r in apply_results if r["status"] == "applied")
    print(f"\nDone: {applied}/{len(ready_urls)} applied.")


if __name__ == "__main__":
    main()
