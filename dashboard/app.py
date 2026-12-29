
# ============================================================
# AI-POWERED BANKING SUPPORT & FRAUD INTELLIGENCE SYSTEM
# Complete Functional Streamlit Dashboard
# ============================================================

import sys
import html
import sqlite3
import threading
import textwrap

from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATABASE_PATH = (
    PROJECT_DIR / "database" / "banking_intelligence.db"
)

LLM_URL = "http://127.0.0.1:8080"

st.set_page_config(
    page_title="Banking AI | Intelligence Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# HTML UTILITIES
# ============================================================

def render_html(content):

    content = textwrap.dedent(content).strip()

    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(
            content.replace("\n", " "),
            unsafe_allow_html=True
        )


def escape(value):
    return html.escape(str(value))


# ============================================================
# DATABASE IMPORTS
# ============================================================

try:

    from src.database import (
        create_chat_session,
        get_chat_session,
        update_chat_session_status,
        save_chat_interaction,
        get_dashboard_statistics,
        list_chat_interactions,
        get_chat_interaction,
        get_session_history,
        list_chat_sessions,
        list_fraud_assessments,
        add_feedback
    )

except Exception as error:

    st.error(f"Database module import failed: {error}")
    st.stop()


# ============================================================
# CUSTOM CSS
# ============================================================

render_html("""
<style>

:root {
    color-scheme: dark;
}

.stApp {
    background: #09090B;
    color: #F4F4F5;
}

.stApp, .stApp p, .stApp label {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #F4F4F5 !important;
    font-weight: 650;
    letter-spacing: -0.5px;
}

.stApp p {
    line-height: 1.7;
}

.block-container {
    max-width: 1550px;
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none;
}

[data-testid="stToolbar"] {
    visibility: hidden;
}

#MainMenu, footer {
    visibility: hidden;
}

/* ================= BRAND HEADER ================= */

.brand-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 20px;
    padding: 12px 0 25px;
    margin-bottom: 15px;
    border-bottom: 1px solid #27272A;
}

.brand-left {
    display: flex;
    align-items: center;
    gap: 15px;
}

.brand-logo {
    width: 54px;
    height: 54px;
    border-radius: 15px;
    background: linear-gradient(135deg, #34D399, #059669);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #052E16;
    font-size: 25px;
    font-weight: 800;
    box-shadow: 0 0 30px rgba(16,185,129,0.15);
}

.brand-title {
    color: #FAFAFA;
    font-size: 27px;
    font-weight: 750;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: #6EE7B7;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 2.4px;
}

.status-group {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.system-status {
    display: flex;
    align-items: center;
    gap: 9px;
    background: #101B16;
    border: 1px solid #244438;
    color: #A7F3D0;
    padding: 10px 16px;
    border-radius: 30px;
    font-size: 12px;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
}

/* ================= TOP NAVIGATION ================= */

.st-key-navigation div[data-testid="stRadio"] > div {
    background: #111113;
    border: 1px solid #27272A;
    padding: 7px;
    border-radius: 13px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}

.st-key-navigation div[data-testid="stRadio"] label {
    flex: 1;
    justify-content: center;
    padding: 12px 16px;
    border-radius: 8px;
    cursor: pointer;
    min-width: 120px;
}

.st-key-navigation div[data-testid="stRadio"] label:hover {
    background: #17251F;
}

.st-key-navigation div[data-testid="stRadio"]
label:has(input:checked) {
    background: #064E3B;
}

.st-key-navigation div[data-testid="stRadio"]
label:has(input:checked) p {
    color: #A7F3D0 !important;
    font-weight: 650;
}

/* ================= HERO ================= */

.hero {
    background:
        radial-gradient(
            circle at 95% 15%,
            rgba(16,185,129,0.20),
            transparent 45%
        ),
        linear-gradient(
            110deg,
            #0D211B,
            #101614,
            #0B1511
        );
    border: 1px solid #1B4937;
    border-radius: 20px;
    padding: 45px;
    margin-top: 22px;
    margin-bottom: 25px;
}

.hero-eyebrow {
    color: #34D399;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 15px;
}

.hero-title {
    color: #FAFAFA;
    font-size: clamp(30px, 4vw, 44px);
    font-weight: 750;
    letter-spacing: -1.5px;
    line-height: 1.2;
    margin-bottom: 15px;
}

.hero-description {
    color: #A1B9AE;
    font-size: 16px;
    line-height: 1.8;
    max-width: 850px;
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 25px;
}

.hero-tag {
    color: #A7F3D0;
    background: rgba(16,185,129,0.08);
    border: 1px solid #24513F;
    padding: 7px 14px;
    border-radius: 7px;
    font-size: 11px;
    font-weight: 600;
}

/* ================= SECTION HEADINGS ================= */

.section-heading {
    color: #F4F4F5;
    font-size: 24px;
    font-weight: 650;
    margin-top: 25px;
    margin-bottom: 6px;
}

.section-description {
    color: #A1A1AA;
    font-size: 13px;
    margin-bottom: 20px;
}

/* ================= KPI CARDS ================= */

.kpi-card {
    background: linear-gradient(145deg, #151B18, #111113);
    border: 1px solid #28352F;
    border-radius: 15px;
    padding: 24px;
    min-height: 155px;
    margin-bottom: 12px;
    transition: border-color 0.2s ease;
}

.kpi-card:hover {
    border-color: #10B981;
}

.kpi-accent {
    height: 3px;
    width: 30px;
    border-radius: 3px;
    margin-bottom: 17px;
}

.kpi-label {
    color: #A1A1AA;
    font-size: 13px;
    font-weight: 550;
    margin-bottom: 14px;
}

.kpi-value {
    font-size: clamp(23px, 2.5vw, 35px);
    font-weight: 750;
    letter-spacing: -1.2px;
    line-height: 1.1;
    overflow-wrap: anywhere;
}

.kpi-description {
    color: #94949D;
    font-size: 11px;
    margin-top: 12px;
}

/* ================= MODULE CARDS ================= */

.module-icon {
    width: 48px;
    height: 48px;
    border-radius: 12px;
    background: #103326;
    border: 1px solid #1E503B;
    color: #6EE7B7;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    font-weight: 750;
    margin-bottom: 15px;
}

.module-title {
    color: #F4F4F5;
    font-size: 21px;
    font-weight: 650;
    margin-bottom: 10px;
}

.module-description {
    color: #A1A1AA;
    font-size: 14px;
    line-height: 1.7;
    min-height: 65px;
}

.module-feature {
    color: #6EE7B7;
    font-size: 12px;
    margin-top: 12px;
    margin-bottom: 15px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #28352F !important;
    border-radius: 15px !important;
}

/* ================= BUTTONS ================= */

div.stButton > button,
div.stFormSubmitButton > button {
    background: #102A20;
    border: 1px solid #24563E;
    border-radius: 9px;
    color: #A7F3D0;
    min-height: 44px;
    font-weight: 600;
    transition: all 0.2s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #10B981;
    border-color: #34D399;
    color: #052E16;
}

div.stButton > button:hover p,
div.stFormSubmitButton > button:hover p {
    color: #052E16 !important;
}

/* ================= CHAT INTERFACE ================= */

[data-testid="stChatMessage"] {
    background: #141817;
    border: 1px solid #28352F;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    border-radius: 12px;
}

.intelligence-item {
    background: #111713;
    border: 1px solid #28352F;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 10px;
}

.intelligence-label {
    color: #A1A1AA;
    font-size: 11px;
    margin-bottom: 6px;
}

.intelligence-value {
    color: #A7F3D0;
    font-size: 16px;
    font-weight: 650;
    overflow-wrap: anywhere;
}

/* ================= INPUTS ================= */

div[data-baseweb="input"],
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] {
    background-color: #141817;
    border-color: #303B35;
    border-radius: 9px;
}

/* ================= TABLES ================= */

div[data-testid="stDataFrame"] {
    border: 1px solid #28352F;
    border-radius: 12px;
    overflow: hidden;
}

/* ================= TECHNOLOGY ================= */

.technology-panel {
    background: #111113;
    border: 1px solid #27272A;
    border-radius: 12px;
    padding: 20px;
    min-height: 100px;
}

.technology-name {
    color: #F4F4F5;
    font-size: 15px;
    font-weight: 650;
    margin-bottom: 7px;
}

.technology-description {
    color: #A1A1AA;
    font-size: 12px;
    line-height: 1.6;
}

/* ================= NOTICE ================= */

.notice-panel {
    background: #101D17;
    border: 1px solid #234334;
    border-left: 4px solid #10B981;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 20px 0;
    color: #A7F3D0;
    font-size: 13px;
    line-height: 1.8;
}

/* ================= FOOTER ================= */

.custom-footer {
    border-top: 1px solid #27272A;
    margin-top: 45px;
    padding-top: 22px;
    text-align: center;
    color: #94949D;
    font-size: 12px;
    line-height: 1.9;
}

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 25px;
    }

    .hero-title {
        font-size: 30px;
    }

    .brand-title {
        font-size: 21px;
    }
}

</style>
""")


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "navigation": "Overview",
    "chat_session_id": None,
    "messages": [],
    "latest_result": None,
    "latest_interaction_id": None,
    "fraud_result": None,
    "fraud_interaction_id": None,
    "pending_query": None
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# MODEL LOADING AND RESOURCE CACHING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_chatbot():

    from src.chatbot import BankingChatbot

    chatbot = BankingChatbot()

    return chatbot, threading.RLock()


# ============================================================
# CONNECTION CHECKS
# ============================================================

def check_database():

    if not DATABASE_PATH.is_file():
        return False, "Database file not found."

    connection = None

    try:

        connection = sqlite3.connect(
            DATABASE_PATH.as_uri() + "?mode=ro",
            uri=True,
            timeout=3
        )

        connection.execute(
            "SELECT COUNT(*) FROM chat_sessions"
        ).fetchone()

        return True, None

    except Exception as error:

        return False, str(error)

    finally:

        if connection is not None:
            connection.close()


@st.cache_data(ttl=10, show_spinner=False)
def check_llm_server():

    try:

        response = requests.get(
            f"{LLM_URL}/health",
            timeout=2
        )

        return (
            response.status_code == 200
            and response.json().get("status") == "ok"
        )

    except Exception:

        return False


database_connected, database_error = check_database()

llm_connected = check_llm_server()

if not database_connected:

    st.error(f"Database connection failed: {database_error}")
    st.stop()


# ============================================================
# UI UTILITIES
# ============================================================

def navigate_to(page):

    st.session_state["navigation"] = page


def format_value(value, decimals=0):

    if value is None:
        return "—"

    if decimals:
        return f"{value:,.{decimals}f}"

    return f"{value:,}"


def risk_color(risk):

    return {
        "High": "#F87171",
        "Medium": "#FBBF24",
        "Low": "#34D399"
    }.get(risk, "#A1A1AA")


def render_section(title, description=""):

    render_html(f"""
        <div class="section-heading">
            {escape(title)}
        </div>

        <div class="section-description">
            {escape(description)}
        </div>
    """)


def render_notice(message):

    render_html(f"""
        <div class="notice-panel">
            {escape(message)}
        </div>
    """)


def render_kpi(
    label,
    value,
    description,
    color="#34D399"
):

    render_html(f"""
        <div class="kpi-card">

            <div class="kpi-accent"
                 style="background:{color};">
            </div>

            <div class="kpi-label">
                {escape(label)}
            </div>

            <div class="kpi-value"
                 style="color:{color};">
                {escape(value)}
            </div>

            <div class="kpi-description">
                {escape(description)}
            </div>

        </div>
    """)


def render_metrics(metrics):

    columns = st.columns(len(metrics))

    for column, metric in zip(columns, metrics):

        with column:
            render_kpi(*metric)


def render_intelligence(
    label,
    value,
    color="#A7F3D0"
):

    render_html(f"""
        <div class="intelligence-item">

            <div class="intelligence-label">
                {escape(label)}
            </div>

            <div class="intelligence-value"
                 style="color:{color};">
                {escape(value)}
            </div>

        </div>
    """)


def render_table(records, columns=None):

    if not records:
        st.info("No records available.")
        return

    dataframe = pd.DataFrame(records)

    if columns is not None:

        available = [
            column for column in columns
            if column in dataframe.columns
        ]

        dataframe = dataframe[available]

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )


def render_module_card(
    icon,
    title,
    description,
    features,
    target,
    key
):

    with st.container(border=True):

        render_html(f"""
            <div class="module-icon">
                {escape(icon)}
            </div>

            <div class="module-title">
                {escape(title)}
            </div>

            <div class="module-description">
                {escape(description)}
            </div>

            <div class="module-feature">
                {escape(features)}
            </div>
        """)

        st.button(
            "Open module →",
            key=key,
            use_container_width=True,
            on_click=navigate_to,
            args=(target,)
        )


def render_technology(name, description):

    render_html(f"""
        <div class="technology-panel">

            <div class="technology-name">
                {escape(name)}
            </div>

            <div class="technology-description">
                {escape(description)}
            </div>

        </div>
    """)


def render_status(label, connected):

    color = (
        "#34D399"
        if connected
        else "#F87171"
    )

    return f"""
        <div class="system-status">

            <span class="status-dot"
                  style="background:{color};
                         box-shadow:0 0 8px {color};">
            </span>

            {escape(label)}

        </div>
    """


# ============================================================
# CHAT SESSION MANAGEMENT
# ============================================================

def ensure_chat_session():

    session_id = st.session_state["chat_session_id"]

    if session_id:

        session = get_chat_session(session_id)

        if (
            session
            and session["session_status"] == "Active"
        ):
            return session_id

        st.session_state["messages"] = []
        st.session_state["latest_result"] = None
        st.session_state["latest_interaction_id"] = None

    session_id = create_chat_session()

    st.session_state["chat_session_id"] = session_id

    return session_id


def start_new_conversation():

    old_session_id = st.session_state["chat_session_id"]

    if old_session_id:

        session = get_chat_session(old_session_id)

        if session and session["session_status"] == "Active":

            update_chat_session_status(
                old_session_id,
                "Closed"
            )

    st.session_state["chat_session_id"] = None
    st.session_state["messages"] = []
    st.session_state["latest_result"] = None
    st.session_state["latest_interaction_id"] = None
    st.session_state["pending_query"] = None


def select_example(query):

    st.session_state["pending_query"] = query


# ============================================================
# INFERENCE AND DATABASE STORAGE
# ============================================================

def execute_chatbot(
    query,
    transaction=None,
    session_id=None
):

    query = query.strip()

    if not query:
        raise ValueError("Please enter a valid banking query.")

    if session_id is None:
        session_id = ensure_chat_session()

    chatbot, inference_lock = load_chatbot()

    with inference_lock:

        result = chatbot.chat(
            query,
            transaction=transaction
        , session_id=session_id)

    if not isinstance(result, dict):
        raise RuntimeError("Invalid chatbot result.")

    if not result.get("response"):
        raise RuntimeError("Chatbot returned an empty response.")

    interaction_id = None
    storage_error = None

    try:

        storage_result = save_chat_interaction(
            session_id,
            result
        )

        interaction_id = storage_result["interaction_id"]

    except Exception as error:

        storage_error = str(error)

    return result, interaction_id, storage_error


# ============================================================
# RESPONSE DETAILS
# ============================================================

def render_actions(result):

    with st.expander("Recommended Customer Actions"):

        actions = result.get("customer_actions", [])

        if actions:

            for action in actions:
                st.write(f"- {action}")

        else:
            st.caption("No customer recommendations.")

    with st.expander("Recommended Staff Actions"):

        actions = result.get("staff_actions", [])

        if actions:

            for action in actions:
                st.write(f"- {action}")

        else:
            st.caption("No staff recommendations.")

    st.caption(
        "Recommendations only. No automatic banking "
        "actions are performed."
    )


def render_sources(result):

    with st.expander("Cited Policy Sources"):

        sources = result.get("cited_sources", [])

        if not sources:

            st.caption("No policy citations available.")

        else:

            for source in sources:

                source_name = source.get(
                    "source",
                    source.get("source_file", "Unknown")
                )

                st.markdown(
                    f"**{source_name}**"
                )

                st.write(
                    source.get("section", "")
                )

                st.caption(
                    f"Chunk: {source.get('chunk_id', '—')}"
                )

                score = source.get("similarity_score")

                if score is not None:

                    st.caption(
                        f"Retrieval similarity: {score:.4f}"
                    )

                st.divider()

    with st.expander("All Retrieved Policy Sources"):

        sources = result.get("retrieved_sources", [])

        if sources:
            render_table(sources)
        else:
            st.caption("No retrieved policy sources.")


def render_feedback(interaction_id, key_prefix):

    if interaction_id is None:
        return

    with st.expander("Rate This Response"):

        with st.form(
            f"{key_prefix}_feedback_{interaction_id}",
            clear_on_submit=True
        ):

            rating = st.select_slider(
                "Response rating",
                options=[1, 2, 3, 4, 5],
                value=5
            )

            comments = st.text_area(
                "Comments (optional)",
                max_chars=2000
            )

            submitted = st.form_submit_button(
                "Submit Feedback",
                use_container_width=True
            )

            if submitted:

                try:

                    add_feedback(
                        int(interaction_id),
                        int(rating),
                        comments
                    )

                    st.success("Feedback saved successfully.")

                except Exception as error:

                    st.error(
                        f"Unable to save feedback: {error}"
                    )


def render_response_intelligence(result):

    if not result:

        render_intelligence(
            "Predicted Intent",
            "Awaiting query"
        )

        render_intelligence(
            "Customer Emotion",
            "Awaiting query"
        )

        render_intelligence(
            "Risk Level",
            "Not assessed"
        )

        render_intelligence(
            "Urgency",
            "—"
        )

        render_intelligence(
            "Response Time",
            "—"
        )

        return

    risk = result.get("risk_level", "Unknown")

    response_time = result.get(
        "total_response_time_seconds",
        result.get("response_time_seconds")
    )

    render_intelligence(
        "Predicted Intent",
        result.get("predicted_intent", "—")
    )

    render_intelligence(
        "Customer Emotion",
        result.get("emotion", "—")
    )

    render_intelligence(
        "Risk Level",
        risk,
        risk_color(risk)
    )

    render_intelligence(
        "Urgency",
        result.get("urgency", "—"),
        risk_color(risk)
    )

    render_intelligence(
        "Response Time",
        f"{response_time:.2f}s"
        if response_time is not None else "—"
    )

    render_intelligence(
        "Response Type",
        result.get("response_type", "—")
    )

    render_intelligence(
        "Policy Citations",
        len(result.get("cited_sources", []))
    )

    if result.get("fallback_used"):

        st.warning("Fallback response used.")

    if result.get("validation_passed") is False:

        st.warning("Response validation did not pass.")

    st.caption(
        "Human review required. Model outputs are "
        "not guaranteed to be correct."
    )


# ============================================================
# BRAND HEADER
# ============================================================

database_status = render_status(
    "Database connected",
    database_connected
)

llm_status = render_status(
    "LLM online" if llm_connected else "LLM offline",
    llm_connected
)

render_html(f"""
    <div class="brand-header">

        <div class="brand-left">

            <div class="brand-logo">B</div>

            <div>

                <div class="brand-title">
                    Banking AI
                </div>

                <div class="brand-subtitle">
                    INTELLIGENCE PLATFORM
                </div>

            </div>

        </div>

        <div class="status-group">
            {database_status}
            {llm_status}
        </div>

    </div>
""")


# ============================================================
# TOP NAVIGATION
# ============================================================

NAVIGATION = [
    "Overview",
    "AI Assistant",
    "Fraud Assessment",
    "History",
    "Analytics"
]

with st.container(key="navigation_container"):

    selected_page = st.radio(
        "Application navigation",
        NAVIGATION,
        horizontal=True,
        key="navigation",
        label_visibility="collapsed"
    )


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

def overview_page():

    render_html("""
        <div class="hero">

            <div class="hero-eyebrow">
                INTELLIGENT BANKING WORKSPACE
            </div>

            <div class="hero-title">
                Banking Intelligence Center
            </div>

            <div class="hero-description">
                A unified AI-powered platform for intelligent
                banking assistance, policy-grounded responses,
                transaction fraud assessment and operational
                intelligence.
            </div>

            <div class="hero-tags">

                <span class="hero-tag">
                    Natural Language Processing
                </span>

                <span class="hero-tag">
                    Retrieval-Augmented Generation
                </span>

                <span class="hero-tag">
                    Machine Learning
                </span>

                <span class="hero-tag">
                    Local AI
                </span>

            </div>

        </div>
    """)

    render_section(
        "Operational Overview",
        "Live operational statistics from SQLite."
    )

    try:

        stats = get_dashboard_statistics()

    except Exception as error:

        st.error(f"Unable to load statistics: {error}")
        stats = {}

    rating = stats.get("average_rating")

    render_metrics([
        (
            "Total Interactions",
            format_value(stats.get("total_interactions")),
            "Recorded banking conversations",
            "#34D399"
        ),
        (
            "High-Risk Queries",
            format_value(stats.get("high_risk_interactions")),
            "Interactions requiring high-risk review",
            "#F87171"
        ),
        (
            "Flagged Transactions",
            format_value(stats.get("flagged_transactions")),
            "Model-flagged transaction assessments",
            "#FBBF24"
        ),
        (
            "Customer Rating",
            f"{rating:.1f}/5"
            if rating is not None else "—",
            "Average submitted feedback",
            "#60A5FA"
        )
    ])

    render_section(
        "Intelligence Modules",
        "Access the banking intelligence workspace."
    )

    modules = [
        (
            "AI",
            "AI Banking Assistant",
            "Ask banking questions and receive policy-grounded "
            "responses with intent, emotion and risk analysis.",
            "NLP · RAG · Local LLM",
            "AI Assistant",
            "open_assistant"
        ),
        (
            "FR",
            "Fraud Assessment",
            "Evaluate fictional transactions using machine "
            "learning and rule-based fraud intelligence.",
            "Gradient Boosting · Risk Assessment",
            "Fraud Assessment",
            "open_fraud"
        ),
        (
            "CH",
            "Conversation History",
            "Review stored interactions, risk classifications, "
            "policy citations and customer feedback.",
            "SQLite · Session Records",
            "History",
            "open_history"
        ),
        (
            "AN",
            "Banking Analytics",
            "Monitor interaction volumes, fraud flags, "
            "response times and customer satisfaction.",
            "Live Metrics · Data Visualization",
            "Analytics",
            "open_analytics"
        )
    ]

    for start in range(0, len(modules), 2):

        columns = st.columns(2, gap="large")

        for column, module in zip(
            columns,
            modules[start:start + 2]
        ):

            with column:
                render_module_card(*module)

    render_section(
        "Technology Infrastructure",
        "Core technologies supporting the platform."
    )

    technologies = [
        ("MPNet + SVM", "Banking intent classification"),
        ("FAISS", "Semantic policy retrieval"),
        ("Qwen 2.5", "Local response generation"),
        ("SQLite", "Persistent relational storage")
    ]

    columns = st.columns(4)

    for column, technology in zip(
        columns,
        technologies
    ):

        with column:
            render_technology(*technology)

    render_notice(
        "Local demonstration environment. Use fictional "
        "banking and transaction data only. This system "
        "does not perform actual banking operations."
    )


# ============================================================
# PAGE 2: AI BANKING ASSISTANT
# ============================================================

def assistant_page():

    render_section(
        "AI Banking Assistant",
        "Real-time banking assistance powered by NLP and RAG."
    )

    if not llm_connected:

        st.warning(
            "The local LLM server is unavailable. "
            "Direct policy responses may still work, "
            "but generated responses may fail or use fallback."
        )

    header_left, header_right = st.columns([3, 1])

    with header_left:

        session_id = st.session_state["chat_session_id"]

        if session_id:

            st.caption(
                f"Active session: {session_id[:12]}..."
            )

        else:

            st.caption("New banking conversation")

    with header_right:

        if st.button(
            "＋ New Conversation",
            use_container_width=True
        ):

            try:

                start_new_conversation()
                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to close conversation: {error}"
                )

    left, right = st.columns(
        [3, 1],
        gap="large"
    )

    with left:

        with st.container(border=True):

            st.subheader("Banking Conversation")

            chat_area = st.container(height=500)

            with chat_area:

                if not st.session_state["messages"]:

                    with st.chat_message("assistant"):

                        st.markdown(
                            "Hello! I am your AI Banking Assistant."
                        )

                        st.write(
                            "I can assist you with banking policy "
                            "questions related to fraud, loans, "
                            "KYC and account access."
                        )

                        st.caption(
                            "Please use fictional information only."
                        )

                for message in st.session_state["messages"]:

                    with st.chat_message(message["role"]):

                        if message["role"] == "user":

                            st.text(message["content"])

                        else:

                            st.markdown(message["content"])

            user_input = st.chat_input(
                "Ask a banking question...",
                max_chars=2000,
                key="banking_chat_input"
            )

        if not st.session_state["messages"]:

            render_section(
                "Suggested Questions",
                "Select a question to start a conversation."
            )

            examples = [
                "What is the minimum CIBIL score required "
                "for a personal loan?",

                "I noticed an unauthorized transaction "
                "of ₹15,000 on my account.",

                "How often should I update my KYC?",

                "How long does a fraud investigation take?"
            ]

            columns = st.columns(2)

            for index, example in enumerate(examples):

                with columns[index % 2]:

                    st.button(
                        example,
                        key=f"example_{index}",
                        use_container_width=True,
                        on_click=select_example,
                        args=(example,)
                    )

        pending_query = st.session_state.pop(
            "pending_query",
            None
        )

        query = user_input or pending_query

        if query and query.strip():

            query = query.strip()

            try:

                with chat_area:

                    with st.chat_message("user"):
                        st.text(query)

                    with st.chat_message("assistant"):

                        with st.spinner(
                            "Analyzing query and retrieving "
                            "banking knowledge..."
                        ):

                            (
                                result,
                                interaction_id,
                                storage_error
                            ) = execute_chatbot(query)

                st.session_state["messages"].append({
                    "role": "user",
                    "content": query
                })

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": result["response"],
                    "interaction_id": interaction_id
                })

                st.session_state["latest_result"] = result

                st.session_state[
                    "latest_interaction_id"
                ] = interaction_id

                st.session_state[
                    "chat_storage_error"
                ] = storage_error

                st.rerun()

            except Exception as error:

                st.error(
                    f"Chatbot inference failed: {error}"
                )

        latest_result = st.session_state["latest_result"]

        if latest_result:

            storage_error = st.session_state.get(
                "chat_storage_error"
            )

            if storage_error:

                st.warning(
                    "Response generated but not saved to "
                    f"the database: {storage_error}"
                )

            else:

                st.caption(
                    "Latest interaction saved to SQLite."
                )

            render_section(
                "Response Evidence",
                "Policy sources and recommended next actions."
            )

            render_sources(latest_result)

            render_actions(latest_result)

            render_feedback(
                st.session_state["latest_interaction_id"],
                "assistant"
            )

    with right:

        with st.container(border=True):

            st.subheader("Response Intelligence")

            render_response_intelligence(
                st.session_state["latest_result"]
            )

    st.caption(
        "Conversation messages are displayed together, "
        "but each query is currently processed independently."
    )


# ============================================================
# PAGE 3: FRAUD ASSESSMENT
# ============================================================

def fraud_page():

    render_section(
        "Transaction Fraud Assessment",
        "Machine learning and rule-based transaction analysis."
    )

    render_notice(
        "Enter fictional transaction details. "
        "The fraud model uses amount, transaction hour "
        "and day of the week. Its score is not a "
        "calibrated fraud probability."
    )

    left, right = st.columns(2, gap="large")

    with left:

        with st.container(border=True):

            st.subheader("Transaction Details")

            with st.form("transaction_form"):

                amount = st.number_input(
                    "Transaction amount (INR)",
                    min_value=0.01,
                    value=10000.00,
                    step=100.00,
                    format="%.2f"
                )

                hour = st.slider(
                    "Hour of transaction",
                    min_value=0,
                    max_value=23,
                    value=12
                )

                day = st.selectbox(
                    "Day of the week",
                    [
                        "Monday",
                        "Tuesday",
                        "Wednesday",
                        "Thursday",
                        "Friday",
                        "Saturday",
                        "Sunday"
                    ]
                )

                submitted = st.form_submit_button(
                    "Assess Transaction",
                    use_container_width=True
                )

            if submitted:

                transaction = {
                    "amount_inr": float(amount),
                    "hour_of_day": int(hour),
                    "day_of_week": day
                }

                query = (
                    "Assess this fictional transaction "
                    "for potential fraud."
                )

                st.session_state["fraud_result"] = None
                st.session_state["fraud_interaction_id"] = None
                st.session_state["fraud_storage_error"] = None

                fraud_session_id = None

                try:

                    with st.spinner(
                        "Analyzing transaction..."
                    ):

                        fraud_session_id = create_chat_session()

                        (
                            result,
                            interaction_id,
                            storage_error
                        ) = execute_chatbot(
                            query,
                            transaction=transaction,
                            session_id=fraud_session_id
                        )

                    st.session_state["fraud_result"] = result

                    st.session_state[
                        "fraud_interaction_id"
                    ] = interaction_id

                    st.session_state[
                        "fraud_storage_error"
                    ] = storage_error

                except Exception as error:

                    st.error(
                        f"Fraud assessment failed: {error}"
                    )

                finally:

                    if fraud_session_id:

                        try:

                            update_chat_session_status(
                                fraud_session_id,
                                "Closed"
                            )

                        except Exception as error:

                            st.warning(
                                "Unable to close assessment "
                                f"session: {error}"
                            )

        result = st.session_state["fraud_result"]

        if result:

            with st.container(border=True):

                st.subheader("Assessment Explanation")

                st.markdown(
                    result.get("response", "")
                )

                st.caption(
                    result.get("risk_reason", "")
                )

                render_actions(result)

    with right:

        with st.container(border=True):

            st.subheader("Assessment Results")

            result = st.session_state["fraud_result"]

            if not result:

                render_kpi(
                    "Model Fraud Score",
                    "—",
                    "Awaiting transaction assessment"
                )

                render_intelligence(
                    "Fraud Classification",
                    "Not assessed"
                )

                render_intelligence(
                    "Risk Level",
                    "Not assessed"
                )

                render_intelligence(
                    "Model and Rule Agreement",
                    "—"
                )

            else:

                analysis = result.get(
                    "transaction_analysis"
                )

                if not analysis:

                    st.warning(
                        "The chatbot did not return a "
                        "transaction assessment."
                    )

                else:

                    score = analysis.get("fraud_score")
                    prediction = analysis.get("fraud_prediction")
                    label = analysis.get(
                        "prediction_label",
                        "Unknown"
                    )

                    threshold = analysis.get(
                        "classification_threshold"
                    )

                    color = (
                        "#F87171"
                        if prediction == 1
                        else "#34D399"
                    )

                    render_kpi(
                        "Model Fraud Score",
                        f"{score:.4f}"
                        if score is not None else "—",
                        "Uncalibrated model score (0–1)",
                        color
                    )

                    if score is not None:

                        st.progress(
                            min(1.0, max(0.0, float(score)))
                        )

                    render_intelligence(
                        "Fraud Classification",
                        label,
                        color
                    )

                    render_intelligence(
                        "Combined Risk Level",
                        result.get("risk_level", "—"),
                        risk_color(
                            result.get("risk_level")
                        )
                    )

                    render_intelligence(
                        "Classification Threshold",
                        f"{threshold:.2f}"
                        if threshold is not None else "—"
                    )

                    agreement = analysis.get(
                        "model_rule_agreement"
                    )

                    agreement_label = (
                        "Agreement"
                        if agreement is True or agreement == 1
                        else "Disagreement"
                        if agreement is False or agreement == 0
                        else "Unknown"
                    )

                    render_intelligence(
                        "Model and Rule Agreement",
                        agreement_label
                    )

                    inference_time = analysis.get(
                        "inference_time_ms"
                    )

                    render_intelligence(
                        "Model Inference Time",
                        f"{inference_time:.2f} ms"
                        if inference_time is not None else "—"
                    )

                    if prediction == 1:

                        st.warning(
                            "Transaction flagged for human review."
                        )

                    elif prediction == 0:

                        st.info(
                            "Transaction not flagged by the model. "
                            "This does not establish that it is safe."
                        )

                    features = analysis.get(
                        "transaction_features", {}
                    )

                    with st.expander(
                        "Evaluated Transaction Details"
                    ):

                        st.json(features)

                    storage_error = st.session_state.get(
                        "fraud_storage_error"
                    )

                    if storage_error:

                        st.warning(
                            "Assessment generated but not saved: "
                            f"{storage_error}"
                        )

                    elif st.session_state[
                        "fraud_interaction_id"
                    ] is not None:

                        st.success(
                            "Assessment saved to SQLite."
                        )

    render_section(
        "Recorded Fraud Assessments",
        "Previously stored transaction assessments."
    )

    try:

        records = list_fraud_assessments(limit=100)

        render_table(
            records,
            [
                "assessment_id",
                "amount_inr",
                "hour_of_day",
                "day_of_week",
                "fraud_score",
                "prediction_label",
                "risk_level",
                "created_at"
            ]
        )

    except Exception as error:

        st.error(
            f"Unable to retrieve fraud assessments: {error}"
        )


# ============================================================
# PAGE 4: CONVERSATION HISTORY
# ============================================================

def history_page():

    render_section(
        "Conversation History",
        "Explore stored banking interactions and feedback."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        intent_filter = st.selectbox(
            "Banking Intent",
            [
                "All Intents",
                "Fraud/Unauthorized",
                "Loan",
                "KYC",
                "Account Access"
            ]
        )

    with col2:

        risk_filter = st.selectbox(
            "Risk Level",
            ["All Risk Levels", "Low", "Medium", "High"]
        )

    with col3:

        record_limit = st.selectbox(
            "Records per page",
            [10, 25, 50, 100],
            index=1
        )

    page_number = st.number_input(
        "Page number",
        min_value=1,
        value=1,
        step=1
    )

    try:

        records = list_chat_interactions(
            intent=(
                None
                if intent_filter == "All Intents"
                else intent_filter
            ),
            risk_level=(
                None
                if risk_filter == "All Risk Levels"
                else risk_filter
            ),
            limit=record_limit,
            offset=(int(page_number) - 1) * record_limit
        )

        if not records:

            st.info("No matching conversations found.")
            return

        st.caption(
            f"Showing {len(records)} interactions "
            f"on page {page_number}."
        )

        render_table(
            records,
            [
                "interaction_id",
                "created_at",
                "query",
                "predicted_intent",
                "emotion",
                "risk_level",
                "response_time_seconds"
            ]
        )

        render_section(
            "Interaction Details",
            "Inspect a recorded banking conversation."
        )

        selected_id = st.selectbox(
            "Select interaction",
            [
                record["interaction_id"]
                for record in records
            ],
            format_func=lambda value: (
                f"Interaction #{value}"
            )
        )

        interaction = get_chat_interaction(
            int(selected_id)
        )

        if interaction is None:

            st.warning("Interaction no longer exists.")
            return

        left, right = st.columns(
            [3, 1],
            gap="large"
        )

        with left:

            with st.container(border=True):

                with st.chat_message("user"):

                    st.text(
                        interaction["query"]
                    )

                with st.chat_message("assistant"):

                    st.markdown(
                        interaction["response"]
                    )

                st.caption(
                    f"Recorded at: "
                    f"{interaction.get('created_at', '—')} UTC"
                )

            render_sources(interaction)

            render_actions(interaction)

            with st.expander("Transaction Assessment"):

                transaction = interaction.get(
                    "transaction_analysis"
                )

                if transaction:

                    st.json(transaction)

                else:

                    st.caption(
                        "No transaction assessment recorded."
                    )

            with st.expander("Recorded Feedback"):

                feedback = interaction.get("feedback", [])

                if feedback:

                    render_table(feedback)

                else:

                    st.caption("No feedback recorded.")

            render_feedback(
                int(selected_id),
                "history"
            )

        with right:

            with st.container(border=True):

                st.subheader("Interaction Intelligence")

                render_response_intelligence(
                    interaction
                )

    except Exception as error:

        st.error(
            f"Unable to retrieve conversation history: {error}"
        )


# ============================================================
# PAGE 5: BANKING ANALYTICS
# ============================================================

def render_distribution(
    title,
    records,
    color="#10B981"
):

    with st.container(border=True):

        st.subheader(title)

        if not records:

            st.info("No recorded data available.")
            return

        dataframe = pd.DataFrame(records)

        if {"category", "count"}.issubset(
            dataframe.columns
        ):

            st.bar_chart(
                dataframe,
                x="category",
                y="count",
                color=color
            )

        else:

            render_table(records)


def analytics_page():

    render_section(
        "Banking Analytics",
        "Live operational intelligence from SQLite."
    )

    try:

        stats = get_dashboard_statistics()

    except Exception as error:

        st.error(f"Unable to load analytics: {error}")
        return

    response_time = stats.get(
        "average_response_time_seconds"
    )

    render_metrics([
        (
            "Total Sessions",
            format_value(stats.get("total_sessions")),
            "All recorded sessions",
            "#34D399"
        ),
        (
            "Total Interactions",
            format_value(stats.get("total_interactions")),
            "Stored chatbot responses",
            "#60A5FA"
        ),
        (
            "Transactions Assessed",
            format_value(stats.get("total_transactions_assessed")),
            "Recorded fraud assessments",
            "#FBBF24"
        ),
        (
            "Average Response Time",
            f"{response_time:.2f}s"
            if response_time is not None else "—",
            "Recorded chatbot latency",
            "#34D399"
        )
    ])

    render_section(
        "Risk Intelligence",
        "Recorded banking risk classifications."
    )

    render_metrics([
        (
            "Low Risk",
            format_value(stats.get("low_risk_interactions")),
            "Routine banking interactions",
            "#34D399"
        ),
        (
            "Medium Risk",
            format_value(stats.get("medium_risk_interactions")),
            "Interactions requiring additional review",
            "#FBBF24"
        ),
        (
            "High Risk",
            format_value(stats.get("high_risk_interactions")),
            "High-risk banking interactions",
            "#F87171"
        )
    ])

    render_section(
        "Interaction Intelligence",
        "Distribution of recorded banking conversations."
    )

    left, right = st.columns(2, gap="large")

    with left:

        render_distribution(
            "Banking Intent Distribution",
            stats.get("intent_distribution", []),
            "#10B981"
        )

        render_distribution(
            "Customer Emotion Distribution",
            stats.get("emotion_distribution", []),
            "#60A5FA"
        )

    with right:

        render_distribution(
            "Risk Level Distribution",
            stats.get("risk_distribution", []),
            "#F59E0B"
        )

        render_distribution(
            "Response Type Distribution",
            stats.get("response_type_distribution", []),
            "#A78BFA"
        )

    render_section(
        "Interaction Activity",
        "Daily recorded chatbot interaction volumes (UTC)."
    )

    daily_records = stats.get(
        "daily_interactions", []
    )

    with st.container(border=True):

        if daily_records:

            daily_df = pd.DataFrame(daily_records)

            daily_df["date"] = pd.to_datetime(
                daily_df["date"]
            )

            daily_df = daily_df.sort_values("date")

            if len(daily_df) == 1:

                st.bar_chart(
                    daily_df,
                    x="date",
                    y="count",
                    color="#34D399"
                )

            else:

                st.line_chart(
                    daily_df,
                    x="date",
                    y="count",
                    color="#34D399"
                )

        else:

            st.info(
                "Daily activity will appear once "
                "interactions are recorded."
            )

    render_section(
        "Fraud Intelligence",
        "Transaction assessment outcomes."
    )

    render_metrics([
        (
            "Flagged Transactions",
            format_value(stats.get("flagged_transactions")),
            "Transactions flagged by the model",
            "#F87171"
        ),
        (
            "Not Flagged",
            format_value(stats.get("not_flagged_transactions")),
            "Transactions not flagged by the model",
            "#34D399"
        ),
        (
            "Model-Rule Disagreements",
            format_value(stats.get("model_rule_disagreements")),
            "Different model and amount-rule decisions",
            "#FBBF24"
        )
    ])

    render_section(
        "Operational Performance",
        "Response quality indicators and customer feedback."
    )

    flag_rate = stats.get(
        "transaction_flag_rate_percent"
    )

    fallback_rate = stats.get(
        "fallback_rate_percent"
    )

    average_rating = stats.get(
        "average_rating"
    )

    render_metrics([
        (
            "Transaction Flag Rate",
            f"{flag_rate:.1f}%"
            if flag_rate is not None else "—",
            "Flagged share of assessed transactions",
            "#FBBF24"
        ),
        (
            "Fallback Rate",
            f"{fallback_rate:.1f}%"
            if fallback_rate is not None else "—",
            "Share of fallback responses",
            "#A78BFA"
        ),
        (
            "Average Rating",
            f"{average_rating:.1f}/5"
            if average_rating is not None else "—",
            "Average submitted feedback",
            "#60A5FA"
        ),
        (
            "Total Feedback",
            format_value(stats.get("total_feedback")),
            "Submitted customer ratings",
            "#34D399"
        )
    ])

    render_notice(
        "Operational metrics describe recorded application "
        "activity. They do not represent independently "
        "measured model accuracy or confirmed real-world fraud."
    )


# ============================================================
# PAGE ROUTING
# ============================================================

pages = {
    "Overview": overview_page,
    "AI Assistant": assistant_page,
    "Fraud Assessment": fraud_page,
    "History": history_page,
    "Analytics": analytics_page
}

pages[selected_page]()


# ============================================================
# APPLICATION FOOTER
# ============================================================

render_html("""
    <div class="custom-footer">

        <strong style="color:#A7F3D0;">
            BANKING AI
        </strong>

        &nbsp; | &nbsp;

        AI-Powered Banking Support & Fraud Intelligence System

        <br>

        NLP · RAG · Machine Learning · SQLite · Streamlit

        <br>

        Local Demonstration Platform · Fictional Data Only

    </div>
""")
