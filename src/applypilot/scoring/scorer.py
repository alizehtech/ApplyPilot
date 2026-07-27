"""Job fit scoring: LLM-powered evaluation of candidate-job match quality.

Scores jobs on a 1-10 scale by comparing the user's resume against each
job description. All personal data is loaded at runtime from the user's
profile and resume file.
"""

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone

import yaml

from applypilot.config import APP_DIR, RESUME_PATH, load_profile
from applypilot.database import get_connection, get_jobs_by_stage
from applypilot.llm import get_client

log = logging.getLogger(__name__)


# ── Scoring priority ─────────────────────────────────────────────────────
# Score freshest + most-relevant jobs first, so a run that gets cut short
# (rate limits, time budget) still surfaces the best matches rather than
# whatever happened to be fetched first.

# User-editable list (dashboard Setup page writes here). Falls back to this
# default set of companies with a known connection/referral path, used
# when ~/.applypilot/target_companies.yaml doesn't exist yet.
_DEFAULT_TARGET_COMPANIES = [
    "pointclickcare", "shopify", "wealthsimple", "geotab",
    "td", "rbc", "bmo", "scotiabank", "cibc", "manulife",
]

TARGET_COMPANIES_PATH = APP_DIR / "target_companies.yaml"


def _load_target_company_patterns() -> list[re.Pattern]:
    names = _DEFAULT_TARGET_COMPANIES
    if TARGET_COMPANIES_PATH.exists():
        try:
            data = yaml.safe_load(TARGET_COMPANIES_PATH.read_text(encoding="utf-8")) or {}
            loaded = data.get("companies", [])
            if loaded:
                names = loaded
        except (yaml.YAMLError, OSError) as e:
            log.warning("Couldn't read %s, using defaults: %s", TARGET_COMPANIES_PATH, e)

    patterns = []
    for name in names:
        escaped = re.escape(name.strip())
        # Short names (td, rbc, bmo) need word boundaries or they'd match
        # substrings inside unrelated words; longer names don't need them.
        pattern = rf"\b{escaped}\b" if len(name.strip()) <= 3 else escaped
        patterns.append(re.compile(pattern, re.IGNORECASE))
    return patterns


def _is_target_company(job: dict) -> bool:
    text = f"{job.get('company') or ''} {job.get('site') or ''}"
    return any(p.search(text) for p in _load_target_company_patterns())


def _parse_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _priority_key(job: dict, now: datetime) -> tuple:
    """Lower sorts first: (0) fresh + target company, (1) fresh anywhere,
    (2) everything else (backlog) -- each tier then sorted newest-first."""
    dt = _parse_dt(job.get("posted_at")) or _parse_dt(job.get("discovered_at"))
    fresh = dt is not None and (now - dt) <= timedelta(hours=24)
    if fresh and _is_target_company(job):
        tier = 0
    elif fresh:
        tier = 1
    else:
        tier = 2
    return (tier, -(dt.timestamp() if dt else 0.0))


# ── Scoring Prompt ────────────────────────────────────────────────────────

SCORE_PROMPT = """Score candidate fit 1-10 for this job posting.
9-10: near-perfect match, junior/entry/co-op level. 7-8: strong, minor gaps. 5-6: partial. 3-4: significant gaps. 1-2: wrong field or 5+ yrs required.
Adjustments: +2 if "new grad"/"entry level"/"0-2yr"/"co-op"/"intern"; +2 if PointClickCare; -2 if 3+yr specific tech required; -2 if "senior" in title/requirements.
RESPOND ONLY:
SCORE: [1-10]
KEYWORDS: [5 ATS keywords]
REASONING: [1 sentence]"""

def _build_scoring_card(profile: dict, resume_text: str) -> str:
    """Compact candidate summary for the scoring prompt, built from
    profile.json at call time -- avoids sending the full resume on every
    call without hardcoding any one person's data into source (see this
    module's docstring: personal data is loaded at runtime, never hardcoded).
    Falls back to a truncated resume_text if resume_facts isn't filled in.
    """
    personal = profile.get("personal", {})
    experience = profile.get("experience", {})
    skills = profile.get("skills_boundary", {})
    facts = profile.get("resume_facts", {})

    location = ", ".join(p for p in (personal.get("city"), personal.get("country")) if p)
    header = "CANDIDATE: " + (experience.get("target_role") or "candidate")
    extra = ", ".join(p for p in (experience.get("education_level"), location) if p)
    if extra:
        header += f", {extra}"

    lines = [header]

    companies = facts.get("preserved_companies") or []
    if companies:
        lines.append("EXPERIENCE: " + ", ".join(companies))

    skill_line = "|".join(
        g for g in (
            ",".join(skills.get(k, []))
            for k in ("programming_languages", "frameworks", "tools")
        ) if g
    )
    if skill_line:
        lines.append(f"SKILLS: {skill_line}")

    metrics = facts.get("real_metrics") or []
    if metrics:
        lines.append(" | ".join(metrics[:4]))

    card = "\n".join(lines)
    if not companies and not skill_line:
        # Profile's structured fields aren't filled in -- fall back to
        # the raw resume rather than sending an almost-empty card.
        card = f"CANDIDATE RESUME:\n{resume_text[:1500]}"
    return card


def _parse_score_response(response: str) -> dict:
    """Parse the LLM's score response into structured data.

    Args:
        response: Raw LLM response text.

    Returns:
        {"score": int | None, "keywords": str, "reasoning": str}
        score is None if the response didn't contain a parseable SCORE line
        (a malformed response, not a real judgment — must not be conflated
        with a real 1-10 score).
    """
    score = None
    keywords = ""
    reasoning = response

    for line in response.split("\n"):
        line = line.strip()
        if line.startswith("SCORE:"):
            try:
                score = int(re.search(r"\d+", line).group())
                score = max(1, min(10, score))
            except (AttributeError, ValueError):
                score = None
        elif line.startswith("KEYWORDS:"):
            keywords = line.replace("KEYWORDS:", "").strip()
        elif line.startswith("REASONING:"):
            reasoning = line.replace("REASONING:", "").strip()

    return {"score": score, "keywords": keywords, "reasoning": reasoning}


def score_job(resume_text: str, job: dict, retries: int = 2) -> dict:
    """Score a single job against the resume.

    Args:
        resume_text: The candidate's full resume text.
        job: Job dict with keys: title, site, location, full_description.
        retries: Extra attempts on transient errors (network/DNS/rate-limit)
            before giving up, with a short backoff between attempts.

    Returns:
        {"score": int | None, "keywords": str, "reasoning": str}
        score is None on failure (LLM error or unparseable response) — this
        must NOT be written as fit_score=0. A real score is always 1-10, so
        None is the only safe way to mark "needs re-scoring" rather than
        "scored as a bad fit".
    """
    job_text = (
        f"TITLE: {job['title']}\n"
        f"COMPANY: {job['site']}\n"
        f"LOCATION: {job.get('location', 'N/A')}\n\n"
        f"DESCRIPTION:\n{(job.get('full_description') or '')[:800]}"
    )

    card = _build_scoring_card(load_profile(), resume_text)
    messages = [
        {"role": "system", "content": SCORE_PROMPT},
        {"role": "user", "content": f"{card}\n\n---\n\nJOB POSTING:\n{job_text}"},
    ]

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            client = get_client()
            response = client.chat(messages, max_tokens=512, temperature=0.2)
            parsed = _parse_score_response(response)
            if parsed["score"] is not None:
                return parsed
            last_error = ValueError(f"unparseable response: {response[:200]!r}")
        except Exception as e:
            last_error = e

        if attempt < retries:
            log.warning(
                "Scoring attempt %d/%d failed for '%s': %s — retrying",
                attempt + 1, retries + 1, job.get("title", "?"), last_error,
            )
            time.sleep(2 * (attempt + 1))

    log.error("LLM error scoring job '%s': %s", job.get("title", "?"), last_error)
    return {"score": None, "keywords": "", "reasoning": f"LLM error: {last_error}"}


def run_scoring(limit: int = 0, rescore: bool = False) -> dict:
    """Score unscored jobs that have full descriptions.

    Args:
        limit: Maximum number of jobs to score in this run.
        rescore: If True, re-score all jobs (not just unscored ones).

    Returns:
        {"scored": int, "errors": int, "elapsed": float, "distribution": list}
    """
    resume_text = RESUME_PATH.read_text(encoding="utf-8")
    conn = get_connection()

    if rescore:
        jobs = conn.execute("SELECT * FROM jobs WHERE full_description IS NOT NULL").fetchall()
    else:
        # Fetch everything pending (no SQL LIMIT) -- priority order is decided
        # in Python below, then truncated to `limit`. Applying LIMIT in SQL
        # first would just give an arbitrary slice, not the top-priority jobs.
        jobs = get_jobs_by_stage(conn=conn, stage="pending_score", limit=0)

    if not jobs:
        log.info("No unscored jobs with descriptions found.")
        return {"scored": 0, "errors": 0, "elapsed": 0.0, "distribution": []}

    # Convert sqlite3.Row to dicts if needed
    if jobs and not isinstance(jobs[0], dict):
        columns = jobs[0].keys()
        jobs = [dict(zip(columns, row)) for row in jobs]

    now = datetime.now(timezone.utc)
    jobs.sort(key=lambda j: _priority_key(j, now))
    if limit > 0:
        jobs = jobs[:limit]

    log.info("Scoring %d jobs sequentially (priority-ordered: fresh+target > fresh > backlog)...", len(jobs))
    t0 = time.time()
    completed = 0
    errors = 0
    results: list[dict] = []

    for job in jobs:
        result = score_job(resume_text, job)
        result["url"] = job["url"]
        completed += 1

        if result["score"] is None:
            errors += 1

        results.append(result)

        # Write immediately so progress survives if the process is killed.
        # On error, leave fit_score NULL (don't overwrite a real score, and
        # don't fake a 0) so the job stays in the pending_score pool and
        # gets picked up again on the next run instead of being silently
        # dropped forever.
        now = datetime.now(timezone.utc).isoformat()
        if result["score"] is None:
            conn.execute(
                "UPDATE jobs SET fit_score = NULL, score_reasoning = ? WHERE url = ?",
                (f"{result['keywords']}\n{result['reasoning']}", job["url"]),
            )
        else:
            conn.execute(
                "UPDATE jobs SET fit_score = ?, score_reasoning = ?, scored_at = ? WHERE url = ?",
                (result["score"], f"{result['keywords']}\n{result['reasoning']}", now, job["url"]),
            )
        conn.commit()

        log.info(
            "[%d/%d] score=%s  %s",
            completed, len(jobs), result["score"], job.get("title", "?")[:60],
        )

    elapsed = time.time() - t0
    log.info("Done: %d scored in %.1fs (%.1f jobs/sec)", len(results), elapsed, len(results) / elapsed if elapsed > 0 else 0)

    # Score distribution
    dist = conn.execute("""
        SELECT fit_score, COUNT(*) FROM jobs
        WHERE fit_score IS NOT NULL
        GROUP BY fit_score ORDER BY fit_score DESC
    """).fetchall()
    distribution = [(row[0], row[1]) for row in dist]

    return {
        "scored": len(results),
        "errors": errors,
        "elapsed": elapsed,
        "distribution": distribution,
    }
