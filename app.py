# ============================================================
#  app.py — Career Guidance Chatbot
#  Streamlit frontend integrating all 6 pipeline steps
#
#  Run:
#    streamlit run app.py
#
#  Required files in same folder as app.py:
#    skill_vectors.pkl
#    skill_ranking.csv
#    job_roles_cleaned.csv
#    canonical_map.csv
#    unified_courses.csv
#    category_skills.csv
#    qa_faiss.index
#    qa_data.pkl
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import ast
import pickle
import faiss
import math
import re
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer
from groq import Groq

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title = "Career Guidance System",
    page_icon  = "🎯",
    layout     = "wide",
)

# ── GROQ API KEY ─────────────────────────────────────────────
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    # Fallback if secrets aren't set up yet
    GROQ_API_KEY = "your_actual_api_key_here"
GROQ_MODEL   = "llama-3.3-70b-versatile"


# ============================================================
#  CAREER CATEGORY MAPPING — 17 categories
# ============================================================

IT_CATEGORIES = {
    "Data Engineer": [
        "data engineer", "big data engineer", "big data architect",
        "big data specialist", "admin big data", "data architect",
        "data modeler", "principle engineer in big data",
        "database administrator",
    ],
    "Data Scientist": [
        "data scientist", "data science",
        "principle engineer in data analysis",
        "computer research scientist"
    ],
    "Data Analyst": [
        "data analyst", "data analysts",
        "business systems analyst",
    ],
    "ML / AI Engineer": [
        "machine learning engineer", "machine learning architect",
        "artificial intelligence", "artificial intelligence architect",
        "artificial intelligence researcher",
        "artificial intelligence / machine learning leader",
        "artificial intelligence / machine learning sr.leader",
        "principle engineer in artificial intelligence",
        "principle engineer in machine learning"
    ],
    "Software Engineer": [
        "software engineer", "software developer",
        "software development and engineering",
        "embedded software engineer", "computer programmer",
        "programmer", "coder", "developer", "development",
        "entry level software engineer", "entry level software developer",
        "entry level developer", "entry level programmer",
        "new grad software engineer", "junior software engineer",
        "junior software developer", "junior developer", "jr developer",
        "python developer", ".net developer", "java developer",
        "computer systems analyst", "computer hardware engineer",
        "robotics engineer",
    ],
    "DevOps / Cloud Engineer": [
        "devops engineer", "devops architect", "devops manager",
        "devsecops engineer", "devsecops architect",
        "senior devops engineer", "aws devops engineer",
        "azure devops engineer", "gcp devops engineer",
        "cloud engineer", "cloud architect", "cloud administrator",
        "cloud automation engineer", "cloud network engineer",
        "cloud security engineer", "senior cloud architect",
        "site reliability engineer", "sre engineer", "sre architect",
        "senior sre engineer", "kubernetes engineer",
        "kubernetes administrator", "kubernetes operations engineer",
        "docker engineer", "terraform engineer",
        "ansible automation engineer", "puppet engineer",
        "jenkins engineer", "systems administrator", "systems engineer",
        "network engineer", "aws solutions architect",
    ],
    "Security Engineer": [
        "security", "security specialist",
        "information security analyst",
        "application security engineer",
        "cloud security engineer",
        "fortify engineer", "falco engineer", "sonarqube engineer"
    ],
    "QA Engineer": [
        "qa engineer", "pytest engineer", "junit engineer",
        "selenium engineer",
    ],
    "Web / Mobile Developer": [
        "web developer", "web designer",
        "front end developer", "front end web developer",
        "full stack developer", "full stack java developer",
        "full stack python developer", "javascript developer",
        "react developer", "php developer", "mobile app developer",
        "mobile application developer", "android developer",
        "ios developer", "unity developer", "game developer",
        "blockchain developer",
    ],
    "UI / UX Designer": [
        "ui designer", "ui developer", "ux designer",
        "user experience ux and user interface ui design",
        "interaction designer"
    ],
    "IT Manager / Architect": [
        "it manager", "director of engineering", "technical lead",
        "product manager", "information architect",
        "tech sales engineer", "technical account manager",
        "agile project manager", "frameworks specialist",
    ],
}

FINANCE_CATEGORIES = {
    "Financial Analyst": [
        "finance analyst", "financial analyst",
        "finance - fp&a analyst", "operations finance analyst",
        "strategic finance analyst", "sr finance analyst",
        "senior finance analyst",
    ],
    "Accountant": [
        "accountant", "accounting",
        "finance & accounting - staff accountant",
        "finance accounting associate", "finance accounting manager",
        "auditor (accounting/finance)",
        "sr. director of accounting and finance",
        "manager, accounting & finance",
        "director of finance and accounting",
    ],
    "Finance Manager": [
        "finance manager", "director of finance", "finance director",
        "corporate director of finance", "senior finance manager",
        "vp finance", "vice president finance",
        "vice president of finance", "finance leader",
        "finance senior director", "senior director of finance",
        "manager, finance", "manager, corporate finance",
        "finance business partner", "strategic finance manager",
    ],
    "Investment / Portfolio Analyst": [
        "investment", "portfolio analyst",
        "project finance associate", "structured finance associate",
        "trade finance associate", "fundamental fixed income",
        "senior portfolio manager equipment finance",
    ],
    "Risk / Audit Analyst": [
        "auditor", "risk", "financial services risk management",
        "compliance", "consultant, financial services",
        "financial services senior associate/counsel",
        "senior project finance attorney",
    ],
    "Finance Consultant / Systems": [
        "sap finance", "sap cfin consultant", "sap product manager",
        "oracle finance", "d365 finance",
        "peoplesoft finance", "workday finance technical lead",
        "fractional finance consultant",
        "finance project manager", "finance associate",
        "finance specialist", "finance administrator",
        "staff data engineer - people & finance tech",
        "sr. finance systems specialist",
    ],
}

ALL_CATEGORIES = {**IT_CATEGORIES, **FINANCE_CATEGORIES}
DOMAIN_MAP     = {
    **{k: "💻 IT"      for k in IT_CATEGORIES},
    **{k: "💰 Finance" for k in FINANCE_CATEGORIES},
}

DROPDOWN_OPTIONS = (
    ["── IT Roles ──"]      + list(IT_CATEGORIES.keys()) +
    ["── Finance Roles ──"] + list(FINANCE_CATEGORIES.keys())
)


# ============================================================
#  HELPER FUNCTIONS
# ============================================================

def parse_list(val) -> list:
    if pd.isnull(val):
        return []
    try:
        result = ast.literal_eval(val)
        return result if isinstance(result, list) else []
    except:
        return [s.strip() for s in str(val).split(",") if s.strip()]


def find_category(job_title: str) -> str:
    t = job_title.lower().strip()
    for category, keywords in ALL_CATEGORIES.items():
        for kw in keywords:
            if kw in t or t in kw:
                return category
    return "UNMAPPED"


SKILL_BLOCKLIST = {
    "cloud clients", "writing", "modeling", "animation",
    "accessibility", "gamification", "programming", "algorithms",
    "analysis", "analytical skills", "version control", "risk",
    "project management", "finance",
}

TARGET_MIN = 8
TARGET_MAX = 25

EXCLUDE_KEYWORDS = [
    "intern", "internship", "volunteer", "professor",
    "early careers", "rotational program", "summer 2024",
    "opportunity alert"
]

def is_non_job(title: str) -> bool:
    return any(kw in title.lower() for kw in EXCLUDE_KEYWORDS)

def is_english(title: str) -> bool:
    try:
        title.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


# ============================================================
#  SKILL KEYWORDS FOR COURSE MATCHING
# ============================================================

SKILL_KEYWORDS = {
    "structured query language":  ["sql", "structured query"],
    "python":                     ["python"],
    "machine learning":           ["machine learning"],
    "deep learning":              ["deep learning"],
    "artificial intelligence":    ["artificial intelligence", "ai for"],
    "data science":               ["data science"],
    "data analysis":              ["data analysis", "data analytics"],
    "data visualization":         ["data visualization"],
    "natural language processing":["natural language", "nlp"],
    "computer vision":            ["computer vision"],
    "excel":                      ["excel"],
    "power bi":                   ["power bi"],
    "tableau":                    ["tableau"],
    "javascript":                 ["javascript"],
    "java":                       ["learn java", "java programming",
                                   "java developer", "java for beginners",
                                   "java se", "core java"],
    "cloud computing":            ["cloud computing"],
    "amazon web services":        ["aws", "amazon web services"],
    "microsoft azure":            ["azure"],
    "google cloud":               ["google cloud", "gcp"],
    "docker":                     ["docker", "container"],
    "kubernetes":                 ["kubernetes"],
    "financial modeling":         ["financial model"],
    "financial analysis":         ["financial analysis"],
    "financial reporting":        ["financial reporting"],
    "accounting":                 ["accounting"],
    "cybersecurity":              ["cybersecurity", "cyber security"],
    "blockchain":                 ["blockchain"],
    "react":                      ["react"],
    "ms office":                  ["microsoft office", "office 365",
                                   "microsoft 365", "office suite"],
    "automation":                 ["automation", "automate"],
    "linux":                      ["linux", "unix"],
    "git":                        ["git and github", "git version control",
                                   "github for", "intro to git"],
    "hadoop":                     ["hadoop"],
    "spark":                      ["spark", "apache spark", "pyspark"],
    "tensorflow":                 ["tensorflow"],
    "pytorch":                    ["pytorch"],
    "statistics":                 ["statistics", "statistical"],
    "data mining":                ["data mining"],
    "extract transform load":     ["etl", "extract transform"],
    "data model":                 ["data model"],
    "data cleansing":             ["data clean", "data wrangling"],
    "visualization":              ["visualization", "data viz"],
    "investment":                 ["investment", "investing"],
    "risk management":            ["risk management"],
    "variance analysis":          ["variance analysis"],
    "gaap":                       ["gaap", "accounting standard"],
    "sap":                        ["sap"],
    "business analysis":          ["business analysis", "business analyst"],
    "jenkins":                    ["jenkins", "continuous integration"],
    "terraform":                  ["terraform"],
    "ansible":                    ["ansible"],
    "security":                   ["security", "cybersecurity"],
    "test automation":            ["test automation", "automated testing",
                                   "selenium"],
    "junit":                      ["junit", "unit testing", "test driven"],
    "pytest":                     ["pytest", "python testing"],
    "big data":                   ["big data"],
    "budget":                     ["budget", "budgeting"],
    "powerpoint":                 ["powerpoint", "presentation"],
}

def get_keywords(skill: str) -> list:
    s = skill.lower().strip()
    if s in SKILL_KEYWORDS:
        return SKILL_KEYWORDS[s]
    words = [w for w in s.split() if len(w) > 2]
    return [s] + words


# ============================================================
#  LOAD ALL FILES — cached so they load only once
# ============================================================

@st.cache_resource
def load_all():
    """Load all model files once at startup."""
    model       = SentenceTransformer("all-MiniLM-L6-v2")
    skill_vecs  = pickle.load(open("skill_vectors.pkl",   "rb"))
    ranking_df  = pd.read_csv("skill_ranking.csv")
    job_df      = pd.read_csv("job_roles_cleaned.csv")
    canon_df    = pd.read_csv("canonical_map.csv")
    courses_df  = pd.read_csv("unified_courses.csv")
    cat_df      = pd.read_csv("category_skills.csv")
    qa_df       = pd.read_pickle("qa_data.pkl")
    qa_index    = faiss.read_index("qa_faiss.index")
    groq_client = Groq(api_key=GROQ_API_KEY)

    # Pre-process
    job_df         = job_df[~job_df["job_title"].apply(is_non_job)].reset_index(drop=True)
    job_df["category"] = job_df["job_title"].apply(find_category)
    courses_df["title_lower"] = courses_df["title"].str.lower().str.strip()
    alias_map      = dict(zip(canon_df["alias"], canon_df["canonical"]))
    ranking_lookup = dict(zip(
        ranking_df["skill"].str.lower().str.strip(),
        ranking_df["composite_score"]
    ))

    # Build category → required skills
    category_skills = {}
    for category in ALL_CATEGORIES:
        subset = job_df[job_df["category"] == category]
        if len(subset) == 0:
            category_skills[category] = set()
            continue
        skill_counts = {}
        for val in subset["skills"]:
            seen = set()
            for s in parse_list(val):
                c = alias_map.get(s.lower().strip(), s.lower().strip())
                if c in skill_vecs and c not in SKILL_BLOCKLIST:
                    seen.add(c)
            for sk in seen:
                skill_counts[sk] = skill_counts.get(sk, 0) + 1
        n = len(subset)
        thresholds = [i/100 for i in range(10, 85, 5)]
        best_pool = set()
        for t in thresholds:
            min_r = max(1, int(n * t))
            pool  = {s for s, c in skill_counts.items() if c >= min_r}
            if TARGET_MIN <= len(pool) <= TARGET_MAX:
                best_pool = pool
                break
            elif len(pool) >= TARGET_MIN:
                best_pool = pool
        if len(best_pool) < TARGET_MIN:
            min_r     = max(1, int(n * 0.10))
            best_pool = {s for s, c in skill_counts.items() if c >= min_r}
        if len(best_pool) > TARGET_MAX:
            best_pool = {s for s, _ in sorted(
                [(s, skill_counts[s]) for s in best_pool],
                key=lambda x: x[1], reverse=True
            )[:TARGET_MAX]}
        category_skills[category] = best_pool

    return {
        "model":           model,
        "skill_vecs":      skill_vecs,
        "ranking_lookup":  ranking_lookup,
        "alias_map":       alias_map,
        "courses_df":      courses_df,
        "category_skills": category_skills,
        "qa_df":           qa_df,
        "qa_index":        qa_index,
        "groq_client":     groq_client,
    }


# ============================================================
#  CORE PIPELINE FUNCTIONS
# ============================================================

MATCH_THRESHOLD = 0.75
SIM_THRESHOLD   = 0.50
TOP_K           = 3

def recommend(user_skill_input: str, career_category: str, resources) -> dict:
    model          = resources["model"]
    skill_vecs     = resources["skill_vecs"]
    ranking_lookup = resources["ranking_lookup"]
    alias_map      = resources["alias_map"]
    cat_skills     = resources["category_skills"]

    raw   = [s.strip().lower() for s in user_skill_input.split(",") if s.strip()]
    user  = [alias_map.get(s, s) for s in raw]
    reqd  = cat_skills.get(career_category, set())

    if not reqd:
        return {"error": f"No skills found for '{career_category}'"}

    matched = {}
    missing = {}

    if user:
        user_emb = model.encode(user, normalize_embeddings=True)
        for skill in reqd:
            if skill not in skill_vecs:
                continue
            rv   = skill_vecs[skill].reshape(1, -1)
            sims = user_emb @ rv.T
            bi   = int(np.argmax(sims))
            bs   = float(sims[bi].item())
            if bs >= MATCH_THRESHOLD:
                matched[skill] = user[bi]
            else:
                missing[skill] = ranking_lookup.get(skill, 0.0)
    else:
        missing = {s: ranking_lookup.get(s, 0.0) for s in reqd}

    missing_ranked = sorted(missing.items(), key=lambda x: x[1], reverse=True)
    total          = len(matched) + len(missing)
    score_before   = round(len(matched) / total * 100, 1) if total else 0.0

    top5          = dict(missing_ranked[:5])
    missing_after = {k: v for k, v in missing.items() if k not in top5}
    matched_after = {**matched, **top5}
    total_after   = len(matched_after) + len(missing_after)
    score_after   = round(len(matched_after) / total_after * 100, 1) if total_after else 0.0

    return {
        "career_category":       career_category,
        "domain":                DOMAIN_MAP.get(career_category, ""),
        "required_count":        len(reqd),
        "matched":               matched,
        "missing_ranked":        missing_ranked,
        "readiness_before":      score_before,
        "readiness_after_top5":  score_after,
    }


def find_best_course(skill: str, resources) -> dict | None:
    courses_df = resources["courses_df"]
    skill_vecs = resources["skill_vecs"]
    model      = resources["model"]
    keywords   = get_keywords(skill)

    mask = pd.Series([False] * len(courses_df))
    for kw in keywords:
        pattern = r'\b' + re.escape(kw) + r'\b' if len(kw) <= 4 else re.escape(kw)
        mask = mask | courses_df["title_lower"].str.contains(pattern, na=False, regex=True)

    candidates = courses_df[mask].copy()

    if len(candidates) == 0 and skill in skill_vecs:
        sv        = skill_vecs[skill]
        titles    = courses_df["title_lower"].tolist()
        t_embs    = model.encode(titles[:500], normalize_embeddings=True,
                                 batch_size=128, show_progress_bar=False)
        sims      = t_embs @ sv
        bi        = int(np.argmax(sims))
        if float(sims[bi].item()) >= 0.60:
            candidates = courses_df.iloc[[bi]].copy()

    if len(candidates) == 0:
        return None

    candidates = candidates[candidates["title"].apply(is_english)]
    if len(candidates) == 0:
        return None

    c_df = candidates[candidates["source"] == "coursera"]
    e_df = candidates[candidates["source"] == "edx"]
    bc   = c_df.sort_values("enrollments", ascending=False).iloc[0] if len(c_df) > 0 else None
    be   = e_df.sort_values("enrollments", ascending=False).iloc[0] if len(e_df) > 0 else None

    if bc is not None and be is not None:
        winner = bc if bc["enrollments"] >= be["enrollments"] else be
    elif bc is not None:
        winner = bc
    elif be is not None:
        winner = be
    else:
        return None

    return {
        "title":       winner["title"],
        "source":      winner["source"],
        "enrollments": int(winner["enrollments"]),
        "total_hours": float(winner["total_hours"]) if pd.notna(winner["total_hours"]) else None,
        "url":         winner["url"],
    }


def build_plan(course: dict, daily_hours: float, target_days: int, skill: str) -> dict:
    total     = course["total_hours"]
    available = daily_hours * target_days
    today     = datetime.today()
    base      = {**course, "skill": skill, "daily_hours": daily_hours,
                 "target_days": target_days}

    if total is None:
        return {**base, "actual_days": target_days,
                "finish_date": (today + timedelta(days=target_days)).strftime("%d %b %Y"),
                "status": "unknown", "suggested_daily": daily_hours,
                "status_msg": "Duration unknown — using your target."}

    if total <= available:
        d = math.ceil(total / daily_hours)
        return {**base, "actual_days": d,
                "finish_date": (today + timedelta(days=d)).strftime("%d %b %Y"),
                "status": "fits", "suggested_daily": daily_hours,
                "status_msg": f"Finish in {d} days at {daily_hours} hrs/day"}

    elif total <= available * 1.2:
        sug = round(total / target_days, 1)
        d   = math.ceil(total / sug)
        ext = math.ceil(total / daily_hours) - target_days
        return {**base, "actual_days": d,
                "finish_date": (today + timedelta(days=d)).strftime("%d %b %Y"),
                "status": "slight_over", "suggested_daily": sug,
                "status_msg": f"Increase to {sug} hrs/day OR extend by {ext} days"}
    else:
        real = math.ceil(total / daily_hours)
        sug  = round(total / target_days, 1)
        return {**base, "actual_days": real,
                "finish_date": (today + timedelta(days=real)).strftime("%d %b %Y"),
                "status": "too_long", "suggested_daily": sug,
                "status_msg": f"Need {sug} hrs/day to finish on time OR takes {real} days at current pace"}


def rag_answer(query: str, resources, role_filter: str = None) -> dict:
    model      = resources["model"]
    qa_df      = resources["qa_df"]
    qa_index   = resources["qa_index"]
    groq_cl    = resources["groq_client"]

    qv = model.encode([query], normalize_embeddings=True).astype("float32")
    k  = TOP_K * 5 if role_filter else TOP_K
    scores, idxs = qa_index.search(qv, k)

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1 or float(score) < SIM_THRESHOLD:
            continue
        row = qa_df.iloc[idx]
        if role_filter and row["role"].lower() != role_filter.lower():
            continue
        results.append({"role": row["role"], "question": row["question"],
                        "answer": row["answer"], "similarity": round(float(score), 3)})
        if len(results) >= TOP_K:
            break

    if results and results[0]["similarity"] >= 0.85:
        return {"answer": results[0]["answer"], "confidence": "high",
                "source": "dataset", "sources": results}

    if results:
        combined  = " ".join([r["answer"] for r in results])
        sentences = list(dict.fromkeys(combined.split(". ")))
        return {"answer": ". ".join(sentences[:4]) + ".",
                "confidence": "medium", "source": "dataset", "sources": results}

    # Groq fallback
    role_ctx = f" for someone targeting {role_filter}" if role_filter else ""
    try:
        resp = groq_cl.chat.completions.create(
            model    = GROQ_MODEL,
            messages = [
                {"role": "system",
                 "content": "You are a career guidance assistant for IT and Finance roles. "
                             "Give concise, practical answers in 2-4 sentences."},
                {"role": "user",
                 "content": f"Answer this career question{role_ctx}: {query}"},
            ],
            max_tokens=200, temperature=0.3,
        )
        return {"answer": resp.choices[0].message.content.strip(),
                "confidence": "llm", "source": "groq", "sources": []}
    except Exception as e:
        return {"answer": f"Could not generate answer: {e}",
                "confidence": "error", "source": "error", "sources": []}


# ============================================================
#  STREAMLIT UI
# ============================================================

# Load resources
with st.spinner("Loading models and data..."):
    R = load_all()

# ── SIDEBAR — Q&A Chatbot ────────────────────────────────────
with st.sidebar:
    st.title("💬 Career Q&A")
    st.caption("Ask anything about careers, skills, or roles")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    role_filter_opt = ["No filter"] + sorted(R["qa_df"]["role"].unique().tolist())
    selected_filter = st.selectbox("Filter by role (optional)", role_filter_opt)
    role_filter     = None if selected_filter == "No filter" else selected_filter

    with st.form("chat_form", clear_on_submit=True):
        user_q  = st.text_input("Your question", placeholder="e.g. What skills does a data scientist need?")
        send    = st.form_submit_button("Ask →")

    if send and user_q.strip():
        result = rag_answer(user_q.strip(), R, role_filter=role_filter)
        st.session_state.chat_history.append({
            "q": user_q.strip(), **result
        })

    # Display chat history
    for msg in reversed(st.session_state.chat_history):
        conf   = msg["confidence"]
        badge  = "🟢 HIGH" if conf == "high" else "🟡 MEDIUM" if conf == "medium" else "🤖 LLM"
        src    = "📚 Dataset" if msg["source"] == "dataset" else "🤖 Groq AI"
        with st.container():
            st.markdown(f"**Q:** {msg['q']}")
            st.markdown(f"**A:** {msg['answer']}")
            st.caption(f"{badge} · {src}")
            st.divider()

    if st.session_state.chat_history:
        if st.button("🗑 Clear chat"):
            st.session_state.chat_history = []
            st.rerun()


# ── MAIN AREA ────────────────────────────────────────────────
st.title("🎯 Career Guidance System")
st.caption("Discover your skill gaps, get a personalised learning plan, and ask career questions")

tab1, tab2, tab3 = st.tabs(["📋 My Skills", "📊 Skill Gap Report", "📚 Learning Plan"])


# ── TAB 1 — INPUT ────────────────────────────────────────────
with tab1:
    st.subheader("Tell us about yourself")

    col1, col2 = st.columns([2, 1])

    with col1:
        skill_input = st.text_area(
            "Your current skills",
            placeholder="e.g. python, sql, machine learning, statistics",
            help="Enter your skills separated by commas",
            height=120,
        )

    with col2:
        valid_cats    = [c for c in DROPDOWN_OPTIONS if not c.startswith("──")]
        career_choice = st.selectbox(
            "Target career",
            options  = DROPDOWN_OPTIONS,
            index    = 1,
        )
        if career_choice.startswith("──"):
            st.warning("Please select a career category")

    st.divider()

    if st.button("🔍 Analyse my skills", type="primary", use_container_width=True):
        if not skill_input.strip():
            st.error("Please enter at least one skill.")
        elif career_choice.startswith("──"):
            st.error("Please select a career category.")
        else:
            with st.spinner("Analysing your skills..."):
                result = recommend(skill_input, career_choice, R)
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state["result"]       = result
                st.session_state["skill_input"]  = skill_input
                st.session_state["career_choice"] = career_choice
                st.success(f"Analysis complete for **{career_choice}** — see the Skill Gap Report tab!")


# ── TAB 2 — SKILL GAP REPORT ─────────────────────────────────
with tab2:
    if "result" not in st.session_state:
        st.info("👈 Enter your skills in the 'My Skills' tab first.")
    else:
        res = st.session_state["result"]

        st.subheader(f"Skill Gap Report — {res['career_category']}")
        st.caption(f"Domain: {res['domain']}  ·  Required skills: {res['required_count']}")

        # Readiness scores
        col1, col2, col3 = st.columns(3)
        col1.metric("Readiness now",          f"{res['readiness_before']}%")
        col2.metric("After top 5 courses",    f"{res['readiness_after_top5']}%",
                    delta=f"+{round(res['readiness_after_top5'] - res['readiness_before'], 1)}%")
        col3.metric("Skills matched",         f"{len(res['matched'])} / {res['required_count']}")

        # Progress bars
        st.markdown("**Current readiness**")
        st.progress(res["readiness_before"] / 100)
        st.markdown("**After learning top 5 missing skills**")
        st.progress(res["readiness_after_top5"] / 100)

        st.divider()

        # Matched skills
        if res["matched"]:
            st.markdown("**✅ Skills you already have:**")
            cols = st.columns(4)
            for i, (req, usr) in enumerate(res["matched"].items()):
                cols[i % 4].success(f"✓ {req}")

        st.divider()

        # Missing skills
        if res["missing_ranked"]:
            st.markdown("**❌ Missing skills (ranked by importance):**")
            for i, (skill, score) in enumerate(res["missing_ranked"][:10], 1):
                col1, col2 = st.columns([4, 1])
                col1.error(f"{i}. {skill}")
                col2.caption(f"score: {score:.3f}")
        else:
            st.balloons()
            st.success("🎉 You already have all required skills for this role!")


# ── TAB 3 — LEARNING PLAN ─────────────────────────────────────
with tab3:
    if "result" not in st.session_state:
        st.info("👈 Enter your skills in the 'My Skills' tab first.")
    else:
        res = st.session_state["result"]

        st.subheader(f"Learning Plan — {res['career_category']}")

        if not res["missing_ranked"]:
            st.success("🎉 No missing skills — you're job ready!")
        else:
            col1, col2 = st.columns(2)
            daily_hours = col1.slider("Daily study hours", 0.5, 8.0, 2.0, 0.5)
            target_days = col2.number_input("Target days to complete", 7, 365, 30, 7)

            st.divider()

            top5_missing = res["missing_ranked"][:5]
            total_hrs    = 0

            for i, (skill, score) in enumerate(top5_missing, 1):
                with st.spinner(f"Finding course for {skill}..."):
                    course = find_best_course(skill, R)

                with st.container():
                    st.markdown(f"### {i}. {skill.upper()}")

                    if course is None:
                        st.warning("No relevant course found in dataset for this skill.")
                    else:
                        plan = build_plan(course, daily_hours, int(target_days), skill)

                        status = plan["status"]
                        if status == "fits":
                            st.success(f"✅ {plan['status_msg']}")
                        elif status == "slight_over":
                            st.warning(f"⚠️ {plan['status_msg']}")
                        elif status == "too_long":
                            st.error(f"❌ {plan['status_msg']}")
                        else:
                            st.info(f"ℹ️ {plan['status_msg']}")

                        c1, c2, c3, c4 = st.columns(4)
                        c1.markdown(f"**Course**\n{plan['title']}")
                        c2.markdown(f"**Source**\n{plan['source'].capitalize()}")
                        c3.markdown(f"**Duration**\n{plan['total_hours']} hrs" if plan["total_hours"] else "**Duration**\nUnknown")
                        c4.markdown(f"**Finish by**\n{plan['finish_date']}")

                        st.markdown(f"🔗 [Open course]({plan['url']})")

                        if plan["total_hours"]:
                            total_hrs += plan["total_hours"]

                    st.divider()

            if total_hrs > 0:
                total_days = math.ceil(total_hrs / daily_hours)
                finish     = (datetime.today() + timedelta(days=total_days)).strftime("%d %b %Y")
                st.info(
                    f"📅 **Total plan:** {total_hrs} hrs across {len(top5_missing)} skills  ·  "
                    f"At {daily_hours} hrs/day → **{total_days} days**  ·  "
                    f"Complete by **{finish}**"
                )
