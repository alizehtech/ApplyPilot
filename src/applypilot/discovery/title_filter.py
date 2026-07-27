"""Source-level seniority filter, applied at discovery time before DB insert.

Rejecting obviously-senior postings before they're stored avoids wasting
LLM scoring calls on jobs that were never going to pass anyway (see the
scoring-prompt's own "-2 if senior" rule -- this just moves that judgment
earlier and cheaper, from a Groq call to a regex).
"""

import re

# Titles containing any of these are rejected outright, regardless of
# anything else in the title.
_EXCLUDE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bsenior\b", r"\bsr\.?\b", r"\blead\b", r"\bstaff\b", r"\bprincipal\b",
        r"\bdirector\b", r"\bmanager\b", r"\bhead of\b", r"\bvp\b",
        r"\barchitect\b",
        r"\biii\b", r"\biv\b",
        r"\blevel\s*[345]\b",
    ]
]

# "junior architect" is explicitly allowed even though "architect" alone
# is excluded.
_ARCHITECT_PATTERN = re.compile(r"\barchitect\b", re.IGNORECASE)
_JUNIOR_ARCHITECT_EXCEPTION = re.compile(r"\bjunior\b.*\barchitect\b|\barchitect\b.*\bjunior\b", re.IGNORECASE)

# Description phrases implying a minimum experience bar too high for
# junior/entry/new-grad roles, plus security-clearance requirements (a
# Canadian candidate is never eligible regardless of seniority) -- carried
# over from searches.yaml's old `exclude_titles` list, which was dead
# config (nothing in the codebase ever read it).
_DESC_EXCLUDE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b([5-9]|1[0-9])\+\s*years?\b",       # "5+ years", "10+ years", etc.
        r"\bminimum\s+(?:of\s+)?[5-9]\+?\s*years?\b",
        r"\bextensive experience required\b",
        r"\bclearance required\b",
        r"\bTS/SCI\b",
        r"\bsecurity clearance\b",
    ]
]


def is_acceptable_title(title: str | None) -> bool:
    """True unless the title matches a seniority-exclusion pattern.

    Plain titles with no seniority indicator ("Software Engineer") pass
    through -- they get scored normally rather than auto-rejected. Titles
    containing an explicit junior/entry/new-grad marker also pass (they
    never match the exclude patterns in the first place).
    """
    if not title:
        return True

    for pattern in _EXCLUDE_PATTERNS:
        if pattern.search(title):
            if pattern is _ARCHITECT_PATTERN and _JUNIOR_ARCHITECT_EXCEPTION.search(title):
                continue
            return False
    return True


def has_disqualifying_experience_requirement(description: str | None) -> bool:
    """True if the description states an experience bar too high for
    junior/entry/new-grad roles (e.g. "5+ years", "minimum 5 years")."""
    if not description:
        return False
    return any(pattern.search(description) for pattern in _DESC_EXCLUDE_PATTERNS)


def passes_source_filter(title: str | None, description: str | None = None) -> bool:
    """Combined source-level filter applied before a job is inserted into
    the DB. `description` is optional -- at discovery time it may not be
    available yet (full descriptions often only arrive during enrichment),
    in which case only the title filter applies and the description check
    is deferred to scoring."""
    if not is_acceptable_title(title):
        return False
    if description and has_disqualifying_experience_requirement(description):
        return False
    return True
