"""ApplyPilot dashboard.

Multi-page Streamlit app: edit real pipeline config (profile.json, resume.txt,
searches.yaml, target_companies.yaml), trigger pipeline runs, and browse the
real jobs database.

Run with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

from applypilot.config import (
    APP_DIR,
    CONFIG_DIR,
    DB_PATH,
    PROFILE_PATH,
    RESUME_PATH,
    SEARCH_CONFIG_PATH,
    ensure_dirs,
    load_env,
)
from applypilot.database import get_connection, get_stats, init_db
from applypilot.scoring.scorer import TARGET_COMPANIES_PATH, _DEFAULT_TARGET_COMPANIES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Shared plotly color sequence -- keeps every chart on the same palette
# instead of plotly's defaults, so the dashboard reads as one system.
CHART_COLORS = ["#00D4AA", "#4F8BF9", "#F5A623", "#E8546A", "#8B7FD6", "#5CC8C2"]

load_env()
# Dashboard-specific overrides (e.g. a bigger chat model than scoring uses) --
# loaded after the shared config so it wins on any key both files set.
from dotenv import load_dotenv as _load_dotenv  # noqa: E402
_load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
ensure_dirs()
init_db()

st.set_page_config(page_title="ApplyPilot", page_icon="\U0001f3af", layout="wide")


# ---------------------------------------------------------------------------
# Shared data access
# ---------------------------------------------------------------------------

@st.cache_data(ttl=60)
def load_jobs_df() -> pd.DataFrame:
    """All rows from the jobs table as a DataFrame. Cached 60s so repeated
    page switches don't re-hit SQLite on every rerun, but a run just kicked
    off from the Setup page still shows up within a minute."""
    conn = sqlite3.connect(str(DB_PATH))
    try:
        df = pd.read_sql_query("SELECT * FROM jobs", conn)
    finally:
        conn.close()
    if not df.empty:
        # SQLite returns an all-NULL column (e.g. fit_score before anything's
        # scored) as pandas dtype object, not float -- breaks .round()/comparisons
        # downstream. Coerce explicitly rather than relying on pandas' inference.
        df["fit_score"] = pd.to_numeric(df["fit_score"], errors="coerce")
        df["discovered_dt"] = pd.to_datetime(df["discovered_at"], errors="coerce", utc=True)
        df["applied_dt"] = pd.to_datetime(df["applied_at"], errors="coerce", utc=True)
        df["scored_dt"] = pd.to_datetime(df["scored_at"], errors="coerce", utc=True)
        df["posted_dt"] = pd.to_datetime(df["posted_at"], errors="coerce", utc=True).fillna(df["discovered_dt"])
    return df


# ---------------------------------------------------------------------------
# File I/O helpers — always read-merge-write, never blind overwrite
# ---------------------------------------------------------------------------

def load_profile() -> dict:
    if PROFILE_PATH.exists():
        return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    return {}


def save_profile_sections(personal: dict, work_authorization: dict, compensation: dict) -> None:
    ensure_dirs()
    current = load_profile()
    current["personal"] = {**current.get("personal", {}), **personal}
    current["work_authorization"] = {**current.get("work_authorization", {}), **work_authorization}
    current["compensation"] = {**current.get("compensation", {}), **compensation}
    PROFILE_PATH.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")


def load_resume() -> str:
    if RESUME_PATH.exists():
        return RESUME_PATH.read_text(encoding="utf-8")
    return ""


def save_resume(text: str) -> None:
    ensure_dirs()
    RESUME_PATH.write_text(text, encoding="utf-8")


def extract_resume_text(uploaded_file) -> str:
    """Pull plain text out of an uploaded .txt/.pdf/.docx resume file."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="replace")

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if name.endswith(".docx"):
        import docx
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def load_searches() -> dict:
    if SEARCH_CONFIG_PATH.exists():
        return yaml.safe_load(SEARCH_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    example = CONFIG_DIR / "searches.example.yaml"
    if example.exists():
        return yaml.safe_load(example.read_text(encoding="utf-8")) or {}
    return {}


def save_queries(new_queries: list[dict]) -> None:
    ensure_dirs()
    current = load_searches()
    current["queries"] = new_queries
    SEARCH_CONFIG_PATH.write_text(
        yaml.safe_dump(current, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def save_locations(location: str, country: str) -> None:
    """Update just the location-related keys, leaving queries/boards/etc. untouched."""
    ensure_dirs()
    current = load_searches()
    current["locations"] = [{"location": location, "remote": "remote" in location.lower()}]
    current["country"] = country
    SEARCH_CONFIG_PATH.write_text(
        yaml.safe_dump(current, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def load_target_companies() -> list[str]:
    if TARGET_COMPANIES_PATH.exists():
        data = yaml.safe_load(TARGET_COMPANIES_PATH.read_text(encoding="utf-8")) or {}
        return data.get("companies", []) or list(_DEFAULT_TARGET_COMPANIES)
    return list(_DEFAULT_TARGET_COMPANIES)


def save_target_companies(names: list[str]) -> None:
    ensure_dirs()
    TARGET_COMPANIES_PATH.write_text(
        yaml.safe_dump({"companies": names}, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Visual identity: header banner, chart styling, pipeline health
# ---------------------------------------------------------------------------

def _last_data_update() -> tuple[str, pd.Timedelta | None]:
    """(display string, age) for the most recent discover/score/apply timestamp
    in the DB. age is None when there's no data at all."""
    df = load_jobs_df()
    if df.empty:
        return "no data yet", None
    times = pd.concat([df["discovered_dt"], df["scored_dt"], df["applied_dt"]]).dropna()
    if times.empty:
        return "no data yet", None
    age = pd.Timestamp.now(tz="UTC") - times.max()
    secs = age.total_seconds()
    if secs < 60:
        label = "just now"
    elif secs < 3600:
        label = f"{int(secs // 60)}m ago"
    elif secs < 86400:
        label = f"{int(secs // 3600)}h ago"
    else:
        label = f"{int(secs // 86400)}d ago"
    return label, age


def render_header() -> None:
    """Styled banner shown at the top of every page -- project identity plus
    a live 'last updated' timestamp, instead of a bare st.title()."""
    last_updated, _ = _last_data_update()
    st.markdown(
        f"""
        <div style="
            display:flex; justify-content:space-between; align-items:center;
            padding: 1rem 1.4rem; margin-bottom: 1rem;
            background: linear-gradient(135deg, #141922 0%, #1b2230 100%);
            border: 1px solid #232a38; border-radius: 10px;
        ">
            <div>
                <span style="font-size:1.6rem; font-weight:700; color:#E8EAED;">
                    &#127919; ApplyPilot
                </span>
                <span style="font-size:0.95rem; color:#8b93a1; margin-left:0.85rem;">
                    AI-powered job search, end to end
                </span>
            </div>
            <div style="font-size:0.8rem; color:#5f6773; text-align:right;">
                Last data update<br>
                <span style="color:#00D4AA; font-weight:600;">{last_updated}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(fig, title: str, height: int = 340):
    """Apply one consistent look to every plotly chart in the dashboard:
    same palette, same height, same dark template, a real title instead of
    a bare axis label."""
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        colorway=CHART_COLORS,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _pipeline_health() -> tuple[str, str]:
    """(dot emoji, label) summarizing how fresh the DB is."""
    _, age = _last_data_update()
    if age is None:
        return "\U0001f534", "No data yet"
    hours = age.total_seconds() / 3600
    if hours < 2:
        return "\U0001f7e2", "Up to date"
    if hours < 24:
        return "\U0001f7e1", "Stale (2h+)"
    return "\U0001f534", "Stale (1d+)"


def render_sidebar(pages: dict) -> str:
    """Sidebar shown on every page: pipeline health, quick counts, a
    one-click pipeline run, page navigation, and a version footer."""
    st.sidebar.markdown("## \U0001f3af ApplyPilot")

    stats = get_stats()
    dot, label = _pipeline_health()
    st.sidebar.markdown(f"{dot} **{label}**", help="Based on the most recent discover/score/apply timestamp in the DB.")
    st.sidebar.caption(f"{stats['total']} jobs · {stats['scored']} scored · {stats['applied']} applied")

    if st.sidebar.button(
        "⚡ Run Pipeline", use_container_width=True,
        help="Runs discover → enrich → score right now, from any page.",
    ):
        status = st.sidebar.empty()
        with st.spinner("Running discover → enrich → score..."):
            code, _log = run_stage_streaming(["discover", "enrich", "score"], status)
        status.empty()
        load_jobs_df.clear()
        if code == 0:
            st.sidebar.success("Pipeline finished.")
        else:
            st.sidebar.error(f"Exited with code {code}.")
        st.rerun()

    st.sidebar.divider()
    selected = st.sidebar.radio("Navigate", list(pages.keys()), label_visibility="collapsed")
    st.sidebar.divider()

    try:
        v = _pkg_version("applypilot")
    except PackageNotFoundError:
        v = "dev"
    st.sidebar.caption(f"Built with ApplyPilot · v{v}")

    return selected


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

def run_stage_streaming(stages: list[str], placeholder) -> tuple[int, str]:
    cmd = [sys.executable, "-m", "applypilot", "run", *stages]
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    lines: list[str] = []
    start = time.time()
    for line in iter(proc.stdout.readline, ""):
        lines.append(line)
        elapsed = int(time.time() - start)
        tail = "".join(lines[-40:])
        placeholder.code(f"[{elapsed}s elapsed]\n\n{tail}", language=None)

    proc.wait()
    return proc.returncode, "".join(lines)


def show_run_results() -> None:
    load_jobs_df.clear()
    stats = get_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jobs discovered", stats["total"])
    c2.metric("Scored by LLM", stats["scored"])
    c3.metric("Pending scoring", stats["unscored"])
    c4.metric("Tailored", stats["tailored"])

    df = load_jobs_df()
    top = df[df["fit_score"].notna()].sort_values("fit_score", ascending=False).head(5) if not df.empty else df
    if not top.empty:
        st.caption("Top 5 matches")
        st.dataframe(
            top[["fit_score", "title", "company", "url"]].rename(
                columns={"fit_score": "Score", "title": "Title", "company": "Company", "url": "URL"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("No scored jobs yet.")


# ---------------------------------------------------------------------------
# Page 1: Setup / Profile
# ---------------------------------------------------------------------------

def page_setup() -> None:
    render_header()
    st.title("Setup / Profile")
    st.caption(f"Editing files under {APP_DIR}")

    profile = load_profile()
    personal = profile.get("personal", {})
    work_auth = profile.get("work_authorization", {})
    compensation = profile.get("compensation", {})

    st.header("1. Personal info")

    with st.form("personal_form"):
        col1, col2 = st.columns(2)
        with col1:
            full_name = st.text_input("Full name *", value=personal.get("full_name", ""))
            preferred_name = st.text_input("Preferred name", value=personal.get("preferred_name", ""))
            email = st.text_input("Email *", value=personal.get("email", ""))
            phone = st.text_input("Phone", value=personal.get("phone", ""))
            address = st.text_input("Address", value=personal.get("address", ""))
            city = st.text_input("City", value=personal.get("city", ""))
            province_state = st.text_input("Province/State", value=personal.get("province_state", ""))
            postal_code = st.text_input("Postal/ZIP code", value=personal.get("postal_code", ""))
            country = st.text_input("Country", value=personal.get("country", ""))
        with col2:
            linkedin_url = st.text_input("LinkedIn URL", value=personal.get("linkedin_url", ""))
            github_url = st.text_input("GitHub URL", value=personal.get("github_url", ""))
            portfolio_url = st.text_input("Portfolio URL", value=personal.get("portfolio_url", ""))
            website_url = st.text_input("Personal website URL", value=personal.get("website_url", ""))
            password = st.text_input(
                "Job site password (used for login walls during auto-apply)",
                value=personal.get("password", ""),
                type="password",
            )
            st.markdown("**Work authorization**")
            legally_authorized = st.selectbox(
                "Legally authorized to work in your target country?",
                options=["Yes", "No"],
                index=0 if work_auth.get("legally_authorized_to_work", True) in (True, "Yes") else 1,
                help="Used to auto-answer this exact screening question during auto-apply.",
            )
            require_sponsorship = st.selectbox(
                "Will you now or in the future need sponsorship?",
                options=["Yes", "No"],
                index=0 if work_auth.get("require_sponsorship", False) in (True, "Yes") else 1,
            )
            work_permit_type = st.text_input(
                "Work permit type (e.g. Citizen, PR, Open Work Permit)",
                value=work_auth.get("work_permit_type", ""),
            )
            st.markdown("**Salary expectation**")
            salary_min = st.text_input("Min", value=compensation.get("salary_range_min", ""))
            salary_max = st.text_input("Max", value=compensation.get("salary_range_max", ""))
            salary_currency = st.text_input("Currency", value=compensation.get("salary_currency", "USD"))

        submitted = st.form_submit_button("Save profile")

        if submitted:
            errors = []
            if not full_name.strip():
                errors.append("Full name is required.")
            if not email.strip() or not EMAIL_RE.match(email.strip()):
                errors.append("A valid email is required.")
            for label, val in (("Min salary", salary_min), ("Max salary", salary_max)):
                if val.strip() and not val.strip().replace(",", "").isdigit():
                    errors.append(f"{label} must be a number.")

            if errors:
                for e in errors:
                    st.error(e)
            else:
                save_profile_sections(
                    personal={
                        "full_name": full_name.strip(),
                        "preferred_name": preferred_name.strip(),
                        "email": email.strip(),
                        "phone": phone.strip(),
                        "address": address.strip(),
                        "city": city.strip(),
                        "province_state": province_state.strip(),
                        "postal_code": postal_code.strip(),
                        "country": country.strip(),
                        "linkedin_url": linkedin_url.strip(),
                        "github_url": github_url.strip(),
                        "portfolio_url": portfolio_url.strip(),
                        "website_url": website_url.strip(),
                        "password": password,
                    },
                    work_authorization={
                        "legally_authorized_to_work": legally_authorized == "Yes",
                        "require_sponsorship": require_sponsorship == "Yes",
                        "work_permit_type": work_permit_type.strip(),
                    },
                    compensation={
                        "salary_range_min": salary_min.strip(),
                        "salary_range_max": salary_max.strip(),
                        "salary_currency": salary_currency.strip() or "USD",
                        "salary_expectation": salary_min.strip(),
                    },
                )
                st.success(f"Profile saved to {PROFILE_PATH}")
                st.rerun()

    st.divider()
    st.header("2. Resume")

    uploaded = st.file_uploader(
        "Upload a resume file (.txt, .pdf, .docx) — replaces the text below",
        type=["txt", "pdf", "docx"],
        key="resume_uploader",
    )
    if uploaded is not None and st.session_state.get("_last_resume_upload") != uploaded.file_id:
        try:
            extracted = extract_resume_text(uploaded)
        except Exception as e:
            st.error(f"Couldn't read {uploaded.name}: {e}")
        else:
            st.session_state["_last_resume_upload"] = uploaded.file_id
            st.session_state["resume_text_area"] = extracted
            st.success(f"Loaded {uploaded.name} — review below, then click Save resume.")
            st.rerun()

    resume_text = st.text_area(
        "Paste your full resume text (experience, skills, projects, education)",
        value=load_resume(),
        height=400,
        key="resume_text_area",
    )
    char_count = len(resume_text)
    token_estimate = char_count // 4
    warn = char_count > 20000
    st.caption(
        f"{char_count:,} characters (~{token_estimate:,} tokens estimated)"
        + (" — long resumes cost more per scoring call, consider trimming" if warn else "")
    )

    if st.button("Save resume"):
        if not resume_text.strip():
            st.error("Resume text is empty — nothing saved.")
        else:
            save_resume(resume_text)
            st.success(f"Resume saved to {RESUME_PATH}")

    st.divider()
    st.header("3. Search terms & location")
    st.caption("Job titles ApplyPilot searches for. Tier 1 = highest priority, searched first.")

    searches = load_searches()
    existing_queries = searches.get("queries", [])
    queries_df = (
        pd.DataFrame(existing_queries) if existing_queries else pd.DataFrame(columns=["query", "tier"])
    )

    edited_df = st.data_editor(
        queries_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "query": st.column_config.TextColumn("Search term", required=True),
            "tier": st.column_config.NumberColumn("Tier", min_value=1, max_value=3, step=1, default=2),
        },
        key="queries_editor",
    )

    if st.button("Save search terms"):
        cleaned = []
        for _, row in edited_df.iterrows():
            q = str(row.get("query", "")).strip()
            if not q:
                continue
            try:
                tier = int(row.get("tier", 2))
            except (TypeError, ValueError):
                tier = 2
            tier = min(max(tier, 1), 3)
            cleaned.append({"query": q, "tier": tier})

        if not cleaned:
            st.error("Add at least one search term before saving.")
        else:
            save_queries(cleaned)
            st.success(f"Search terms saved to {SEARCH_CONFIG_PATH}")

    existing_locations = searches.get("locations", [])
    current_location = existing_locations[0]["location"] if existing_locations else "Remote"
    current_country = searches.get("country", "USA")
    loc_col1, loc_col2 = st.columns(2)
    with loc_col1:
        new_location = st.text_input("Location (e.g. 'Toronto, ON', 'Remote')", value=current_location)
    with loc_col2:
        new_country = st.text_input("Country (JobSpy search scope, e.g. 'Canada')", value=current_country)
    if st.button("Save location"):
        save_locations(new_location.strip() or "Remote", new_country.strip() or "Canada")
        st.success(f"Location saved to {SEARCH_CONFIG_PATH}")

    st.divider()
    st.header("4. Target companies", help="Any job whose company/site matches one of these (substring, case-insensitive) is scored before everything else.")
    st.caption(
        "Companies whose postings jump to the front of the scoring queue. "
        f"Read/written to {TARGET_COMPANIES_PATH.name} (used by scoring/scorer.py)."
    )
    companies_df = pd.DataFrame({"company": load_target_companies()})
    edited_companies = st.data_editor(
        companies_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={"company": st.column_config.TextColumn("Company (substring match)", required=True)},
        key="companies_editor",
    )
    if st.button("Save target companies"):
        names = [str(v).strip() for v in edited_companies["company"].tolist() if str(v).strip()]
        if not names:
            st.error("Add at least one company before saving.")
        else:
            save_target_companies(names)
            st.success(f"Target companies saved to {TARGET_COMPANIES_PATH}")

    st.divider()
    st.header("5. Run pipeline")

    col_a, col_b, col_c = st.columns(3)
    run_discover = col_a.button("Run discovery", use_container_width=True)
    run_score = col_b.button("Run scoring", use_container_width=True)
    run_both = col_c.button("Run both", use_container_width=True)
    st.caption(
        "\"Run scoring\" only scores jobs that already have a full description "
        "(the enrich stage fills that in). \"Run both\" runs discover → enrich → score "
        "so scoring has real jobs to work on."
    )

    stages_to_run: list[str] | None = None
    if run_discover:
        stages_to_run = ["discover"]
    elif run_score:
        stages_to_run = ["score"]
    elif run_both:
        stages_to_run = ["discover", "enrich", "score"]

    if stages_to_run:
        st.info(f"Running: {' → '.join(stages_to_run)}")
        log_placeholder = st.empty()
        with st.spinner("Pipeline running..."):
            code, full_log = run_stage_streaming(stages_to_run, log_placeholder)

        if code == 0:
            st.success("Done.")
        else:
            st.error(f"Exited with code {code}. Full output above.")

        with st.expander("Full output"):
            st.code(full_log, language=None)

        st.subheader("Results")
        show_run_results()

    st.divider()

    with st.expander("Danger zone", expanded=False):
        st.subheader("Clear all jobs from database")
        confirm_clear = st.checkbox("I understand this permanently deletes all discovered/scored job data.")
        if st.button("Clear all jobs", disabled=not confirm_clear):
            conn = get_connection()
            conn.execute("DELETE FROM jobs")
            conn.commit()
            load_jobs_df.clear()
            st.success("All jobs cleared.")
            st.rerun()

        st.subheader("Reset search config to defaults")
        st.caption(
            f"Restores {SEARCH_CONFIG_PATH.name} from the packaged example config. "
            "profile.json and resume.txt have no default to restore from, so they're left alone."
        )
        confirm_reset = st.checkbox("I understand this overwrites my current search config.")
        if st.button("Reset search config", disabled=not confirm_reset):
            example = CONFIG_DIR / "searches.example.yaml"
            if example.exists():
                ensure_dirs()
                SEARCH_CONFIG_PATH.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
                st.success(f"Reset {SEARCH_CONFIG_PATH} to defaults.")
                st.rerun()
            else:
                st.error("No default searches.example.yaml found to restore from.")


# ---------------------------------------------------------------------------
# Page 2: Overview
# ---------------------------------------------------------------------------

def page_overview() -> None:
    render_header()
    st.title("Overview")
    df = load_jobs_df()

    total = len(df)
    scored = int(df["fit_score"].notna().sum()) if total else 0
    high_matches = int((df["fit_score"] >= 8).sum()) if total else 0
    applied = int((df["applied_at"].notna() | df["apply_status"].isin(["applied", "applied_manually"])).sum()) if total else 0
    today = pd.Timestamp.now(tz="UTC").normalize()
    found_today = int((df["discovered_dt"] >= today).sum()) if total else 0
    scored_today = int((df["scored_dt"] >= today).sum()) if total else 0

    if total == 0:
        st.info("\U0001f4ed **No jobs yet.** Hit **⚡ Run Pipeline** in the sidebar, or set things up on the Setup page first.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total discovered", total,
              delta=f"+{found_today} today" if found_today else None,
              help="All jobs ever discovered, across every source.")
    c2.metric("Scored", scored,
              delta=f"+{scored_today} today" if scored_today else None,
              help="Jobs the LLM has assigned a 1-10 fit score.")
    c3.metric("High matches (8+)", high_matches, help="Scored jobs with fit_score of 8 or higher.")
    c4.metric("Applied", applied, help="Jobs marked applied or applied_manually.")
    c5.metric("Found today", found_today, help="Jobs discovered since midnight UTC today.")

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        if scored:
            bucket = pd.cut(
                df["fit_score"].dropna(), bins=[0, 4, 6, 8, 10],
                labels=["1-4", "5-6", "7-8", "9-10"], include_lowest=True,
            )
            dist = bucket.value_counts().reindex(["1-4", "5-6", "7-8", "9-10"]).fillna(0)
            fig = px.bar(x=dist.index, y=dist.values, labels={"x": "Score bucket", "y": "Jobs"})
            st.plotly_chart(style_chart(fig, "Score Distribution"), use_container_width=True)
        else:
            st.info("\U0001f4ca No scored jobs yet — run scoring to see the distribution here.")
    with col_b:
        site_counts = df["site"].fillna("Unknown").value_counts()
        fig = px.pie(values=site_counts.values, names=site_counts.index, color_discrete_sequence=CHART_COLORS)
        st.plotly_chart(style_chart(fig, "Jobs by Source"), use_container_width=True)

    st.divider()

    st.subheader("Top companies", help="Ranked by number of postings found; average score only counts jobs that have been scored.")
    comp = df.copy()
    comp["company"] = comp["company"].fillna("Unknown")
    grp = (
        comp.groupby("company")
        .agg(jobs=("url", "count"), avg_score=("fit_score", "mean"))
        .sort_values("jobs", ascending=False)
        .head(10)
    )
    grp["avg_score"] = grp["avg_score"].round(1)
    st.dataframe(grp.reset_index(), hide_index=True, use_container_width=True)

    st.divider()

    st.subheader("Discovery over time")
    by_day = df.dropna(subset=["discovered_dt"]).groupby(df["discovered_dt"].dt.date).size()
    if not by_day.empty:
        fig = px.line(x=by_day.index, y=by_day.values, labels={"x": "Date", "y": "Jobs discovered"})
        st.plotly_chart(style_chart(fig, "Discovery Over Time"), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 3: Job review
# ---------------------------------------------------------------------------

def _score_badge(score: float) -> str:
    """Color-coded score badge: red <5, yellow 5-7, green 8+."""
    if pd.isna(score):
        return "⚪ —"
    s = int(score)
    if s >= 8:
        return f"\U0001f7e2 {s}"
    if s >= 5:
        return f"\U0001f7e1 {s}"
    return f"\U0001f534 {s}"


def page_review() -> None:
    render_header()
    st.title("Job Review")
    df = load_jobs_df()
    if df.empty:
        st.info("\U0001f4ed **No jobs yet.** Run discovery from the Setup page, or hit ⚡ Run Pipeline in the sidebar.")
        return

    search = st.text_input("\U0001f50d Search title or company", "", placeholder="e.g. \"platform engineer\" or \"Shopify\"")

    col1, col2, col3, col4 = st.columns(4)
    min_score = col1.slider("Min score", 0, 10, 0, help="Hide jobs scored below this (unscored jobs are always hidden by this filter unless set to 0).")
    fresh_only = col2.checkbox("Posted < 24h", help="Keep only jobs posted (or discovered, if no posted date) within the last day.")
    platforms = sorted(df["site"].dropna().unique().tolist())
    platform_sel = col3.multiselect("Platform", platforms, default=platforms, help="Source board or career site.")
    status_values = sorted(s for s in df["apply_status"].dropna().unique().tolist())
    status_options = status_values + ["(new)"]
    status_sel = col4.multiselect("Status", status_options, default=status_options, help="Apply-stage status. \"(new)\" means no attempt yet.")

    filt = df.copy()
    filt = filt[filt["fit_score"].fillna(0) >= min_score]
    if fresh_only:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)
        filt = filt[filt["posted_dt"] >= cutoff]
    if platform_sel:
        filt = filt[filt["site"].isin(platform_sel)]
    status_norm = filt["apply_status"].fillna("(new)")
    if status_sel:
        filt = filt[status_norm.isin(status_sel)]
    if search.strip():
        needle = search.strip().lower()
        filt = filt[
            filt["title"].fillna("").str.lower().str.contains(needle, regex=False)
            | filt["company"].fillna("").str.lower().str.contains(needle, regex=False)
        ]

    st.caption(f"{len(filt)} of {len(df)} jobs match filters")

    if filt.empty:
        st.info("\U0001f50d No jobs match the current filters — try widening them.")
        return

    show = filt[["title", "company", "fit_score", "site", "apply_status", "location", "url"]].copy()
    show = show.sort_values("fit_score", ascending=False, na_position="last")
    show["Score"] = show["fit_score"].map(_score_badge)
    show["apply_status"] = show["apply_status"].fillna("new")
    show = show.drop(columns=["fit_score"])
    st.dataframe(
        show.rename(columns={
            "title": "Title", "company": "Company",
            "site": "Source", "apply_status": "Status", "location": "Location", "url": "URL",
        })[["Score", "Title", "Company", "Source", "Status", "Location", "URL"]],
        column_config={"URL": st.column_config.LinkColumn("URL")},
        hide_index=True,
        use_container_width=True,
        height=500,
    )


# ---------------------------------------------------------------------------
# Page 4: Applications
# ---------------------------------------------------------------------------

def page_applications() -> None:
    render_header()
    st.title("Applications")
    df = load_jobs_df()
    if df.empty:
        st.info("\U0001f4ed **No jobs yet.** Nothing to show until discovery has run at least once.")
        return

    applied = df[df["applied_at"].notna() | df["apply_status"].isin(["applied", "applied_manually"])]

    c1, c2 = st.columns(2)
    c1.metric("Total applications", len(applied), help="Jobs marked applied or applied_manually.")
    avg_score = applied["fit_score"].mean() if not applied.empty else float("nan")
    c2.metric("Avg score (applied)", f"{avg_score:.1f}" if pd.notna(avg_score) else "—",
              help="Average fit_score across all applied jobs.")

    st.divider()

    if applied.empty:
        st.info(
            "\U0001f4ec **No applications yet** — approve jobs in Job Review and run "
            "the apply stage to get started."
        )
        return

    show = applied[["title", "company", "fit_score", "site", "apply_status", "applied_at", "url"]]
    st.dataframe(
        show.rename(columns={
            "title": "Title", "company": "Company", "fit_score": "Score", "site": "Source",
            "apply_status": "Status", "applied_at": "Applied at", "url": "URL",
        }),
        column_config={"URL": st.column_config.LinkColumn("URL")},
        hide_index=True,
        use_container_width=True,
    )

    by_day = applied.dropna(subset=["applied_dt"]).groupby(applied["applied_dt"].dt.date).size()
    if not by_day.empty:
        st.divider()
        fig = px.bar(x=by_day.index, y=by_day.values, labels={"x": "Date", "y": "Applications"})
        st.plotly_chart(style_chart(fig, "Applications Over Time"), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 5: Ask the assistant
# ---------------------------------------------------------------------------

def _build_chat_context() -> str:
    stats = get_stats()
    df = load_jobs_df()
    top_jobs = (
        df[df["fit_score"].notna()].sort_values("fit_score", ascending=False).head(30)
        if not df.empty else df
    )
    top_companies = (
        df["company"].fillna("Unknown").value_counts().head(10) if not df.empty else pd.Series(dtype=int)
    )

    lines = [
        f"Total jobs discovered: {stats['total']}",
        f"Scored: {stats['scored']}, unscored: {stats['unscored']}, "
        f"tailored: {stats['tailored']}, applied: {stats['applied']}",
        "",
        "Top companies by job count:",
    ]
    for name, count in top_companies.items():
        lines.append(f"- {name}: {count}")
    lines.append("")
    lines.append("Top scored jobs:")
    for _, row in top_jobs.iterrows():
        lines.append(f"- [{row.get('fit_score')}] {row.get('title')} @ {row.get('company')} ({row.get('site')})")

    return "\n".join(lines)


def page_chat() -> None:
    render_header()
    st.title("Ask the Assistant")
    st.caption(
        "Backed by Groq (llama-3.3-70b-versatile), configured in dashboard/.env — "
        "same account as scoring, different model since a person reads these replies directly."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if not st.session_state.chat_history:
        st.info("\U0001f44b Ask me anything about your job search — e.g. *\"What's my highest scoring job?\"* or *\"How many jobs came in today?\"*")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_msg = st.chat_input("Ask about your job search...")
    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("_Thinking..._")
            try:
                from applypilot.llm import get_client
                system_prompt = (
                    "You are ApplyPilot's assistant, helping the user understand their job search "
                    "pipeline. Answer using only the data below; say so if something isn't in it.\n\n"
                    + _build_chat_context()
                )
                messages = [{"role": "system", "content": system_prompt}] + st.session_state.chat_history[-10:]
                client = get_client()
                reply = client.chat(messages, max_tokens=800, temperature=0.3)
            except Exception as e:
                reply = f"⚠️ LLM call failed: {e}"
            placeholder.markdown(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

PAGES = {
    "Setup / Profile": page_setup,
    "Overview": page_overview,
    "Job Review": page_review,
    "Applications": page_applications,
    "Ask the Assistant": page_chat,
}

selected = render_sidebar(PAGES)
PAGES[selected]()
