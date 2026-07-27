"""Domain filter for the daily review shortlist.

The LLM scorer boosts anything with "junior"/"co-op"/"entry level" in the
posting, which also catches mechanical/civil/industrial-controls roles that
use CAD/PLM tooling (Windchill, SolidWorks, AutoCAD, PLC programming, HVAC)
rather than software engineering skills. Those aren't a software-engineering
fit regardless of score, so they're filtered out of the review file entirely
rather than left for manual rejection.
"""

import re

# Exact-phrase / whole-word matches only — kept narrow so it doesn't also
# exclude legitimate software roles that happen to mention "manufacturing"
# or "electrical" in a healthcare/industrial-digitalization context.
_BLOCKLIST_PATTERNS = [
    r"\bwindchill\b",
    r"\bsolidworks\b",
    r"\bautocad\b",
    r"\bcatia\b",
    r"\brevit\b",
    r"\bansys\b",
    r"\bplc\b",
    r"\bhvac\b",
    r"\bcnc\b",
    r"\bpiping\b",
    r"\bwelding\b",
    r"\bmillwright\b",
    r"\bmachinist\b",
    r"\bhydraulics?\b",
    r"\bpneumatics?\b",
    r"\bbim\b",
    r"\bdrafter\b",
    r"\bdrafting\b",
    r"mechanical engineer",
    r"civil engineer",
    r"structural engineer",
    r"process engineer",
    r"cost sharing engineer",
]
_BLOCKLIST_RE = re.compile("|".join(_BLOCKLIST_PATTERNS), re.IGNORECASE)


def is_offtopic(title: str | None, description: str | None = None) -> bool:
    """True if the title/description match the mechanical/CAD/industrial blocklist."""
    text = f"{title or ''} {description or ''}"
    return bool(_BLOCKLIST_RE.search(text))
