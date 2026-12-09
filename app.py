"""
THE NEUROMETRIC GAZE — Beyond the Unheard (v9.3 · Single-file Streamlit research prototype)
============================================================================================
Created by Agil Chiragli.

Purpose:
  Exploratory research and education on mental-health media representation,
  stigma, lived-experience storytelling, and help-seeking communication.

v9.3 changes:
  • Crisis/distress is a separate safety signal and theme, not a stigma label.
  • Crisis levels describe textual framing only; they are not clinical risk levels.
  • Lexical tone scores are withheld for crisis-flagged text and sparse evidence.
  • Sentence audit reports every sentence, crisis framing, source cues and reversals.
  • Expanded English/Azerbaijani crisis phrase coverage and regression checks.
  • Added discourse-level context for past beliefs, later rejection and belief change.
  • Sentence audit separates speaker/source, stance, time, quotation and uncertainty.
  • Passive disappearance language is surfaced as possible distress, not inferred intent.
  • Added published research findings and links to public lived-experience stories.
  • Retains human-annotation, source-leakage, external-test and survey-study workflows.

Scientific status:
  Prototype only. No independent human-labelled corpus or project participant survey
  has yet been collected. Software regression tests are not empirical accuracy evidence.
  No diagnosis, clinical risk assessment, or causal effect claim is made.
The evidence dossier contains V/P/U provenance labels; an unverified item is never
promoted to verified by inclusion in this application.
"""

from __future__ import annotations

import hashlib
import base64
import html
import io
import json
import math
import re
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except Exception:  # pragma: no cover
    sp_stats = None
    HAS_SCIPY = False

try:
    from sklearn.model_selection import train_test_split, GroupShuffleSplit
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 precision_recall_fscore_support, confusion_matrix,
                                 classification_report as sk_classification_report)
    from sklearn.utils.class_weight import compute_class_weight
    HAS_SKLEARN = True
except Exception:  # pragma: no cover
    HAS_SKLEARN = False

warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# 1. PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="The Neurometric Gaze — Beyond the Unheard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BRAND = {
    "ivory": "#F5F2EB", "navy": "#101D2C", "teal": "#8EB6B0",
    "amber": "#D6A56C", "muted": "#425061", "danger": "#C47D72",
}
APP_VERSION = "9.3"
AUTHOR_NAME = "Agil Chiragli"
SYNTHETIC_SEED = 20260218
SESSION_TTL_SECONDS = 1800  # 30 minutes of inactivity


def _streamlit_version() -> Tuple[int, int]:
    m = re.match(r"(\d+)\.(\d+)", st.__version__)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


STRETCH: Dict[str, Any] = (
    {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}
)
RADIO_SUPPORTS_NONE: bool = _streamlit_version() >= (1, 47)
UNSELECTED = "— Select —"


# =============================================================================
# 2. EDITORIAL DESIGN SYSTEM
# =============================================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500&family=Inter:wght@400;500;600;700&display=swap');
    :root {
      --ink:#101D2C; --ink-2:#14243A; --surface:#1B2C3B; --surface-2:#1B2C3B;
      --surface-3:#243747; --line:rgba(66,80,97,.72); --ivory:#F5F2EB;
      --paper:#B9C9CC; --muted:#8EB6B0; --copper:#D6A56C; --copper-deep:#B98955;
      --slate:#8EB6B0; --slate-dark:#425061; --danger:#C47D72;
    }
    html, body, [class*="css"] { font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif; }
    .stApp { background-color:var(--ink); color:var(--paper); }
    [data-testid="stAppViewContainer"] { background:transparent !important; }
    .block-container { padding-top:2.1rem; padding-bottom:4rem; max-width:1280px; }
    h1,h2,h3,h4,h5,h6 { font-family:'Cormorant Garamond',Georgia,serif !important; color:var(--ivory) !important; font-weight:500 !important; letter-spacing:-.25px; }
    h1 { font-size:3rem !important; line-height:1.08; }
    h2 { font-size:2.15rem !important; line-height:1.16; }
    h3 { font-size:1.55rem !important; line-height:1.22; }
    p, li, label, .stMarkdown, [data-testid="stCaptionContainer"] { color:var(--paper); }
    .stMarkdown a, a { color:var(--copper) !important; text-decoration-color:rgba(189,148,112,.55); }
    [data-testid="stSidebar"] { background:rgba(20,36,58,.97); border-right:1px solid var(--line); }
    [data-testid="stSidebar"] * { color:var(--paper); }
    [data-testid="stSidebar"] [aria-current="page"], [data-testid="stSidebar"] button:hover { background:rgba(189,148,112,.13); }
    div[data-testid="stMetric"] { background:rgba(27,44,59,.94); border:1px solid var(--line); border-top:2px solid var(--copper); padding:16px 18px; border-radius:9px; }
    div[data-testid="stMetric"] label { color:var(--muted) !important; font-size:.82rem !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--ivory) !important; font-weight:600 !important; }
    .kicker,.hero-kicker { text-transform:uppercase; letter-spacing:.17em; font-size:.74rem; font-weight:700; color:var(--copper); margin-bottom:.4rem; }
    .card-amber,.card-teal,.story-card { background:rgba(27,44,59,.94); border:1px solid var(--line); border-radius:9px; padding:1.2rem 1.4rem; margin-bottom:1rem; color:var(--paper); box-shadow:0 8px 24px rgba(0,0,0,.12); }
    .card-amber { border-left:3px solid var(--copper); }
    .card-teal,.story-card { border-left:3px solid var(--slate); }
    .card-teal *, .card-amber *, .story-card * { color:var(--paper); }
    .story-card.amber { border-left-color:var(--copper); }
    .pull-quote { background:rgba(27,44,59,.96); border-left:3px solid var(--copper); padding:1rem 1.3rem; border-radius:0 7px 7px 0; font-style:italic; color:var(--ivory); margin:.9rem 0 1.1rem; font-family:'Cormorant Garamond',serif; font-size:1.45rem; }
    .tag-teal,.tag-amber { display:inline-block; color:var(--ivory); border-radius:999px; padding:.18rem .65rem; font-size:.74rem; font-weight:600; margin-right:.35rem; margin-bottom:.35rem; }
    .tag-teal { background:rgba(109,133,132,.18); border:1px solid rgba(129,144,146,.42); }
    .tag-amber { background:rgba(189,148,112,.15); border:1px solid rgba(189,148,112,.48); }
    .info-box,.danger-box,.success-box { padding:.95rem 1.25rem; border-radius:7px; margin:1rem 0; font-size:.93rem; line-height:1.65; color:var(--paper); }
    .info-box { background:rgba(178,162,135,.09); border-left:3px solid var(--copper); }
    .danger-box { background:rgba(196,125,114,.12); border-left:3px solid var(--danger); }
    .success-box { background:rgba(109,133,132,.13); border-left:3px solid var(--slate); }
    .xai-box { background:rgba(11,21,25,.96); border:1px solid var(--line); border-radius:7px; padding:.9rem 1.1rem; margin:.7rem 0; font-family:'Courier New',monospace; font-size:.85rem; line-height:1.55; color:var(--paper); word-break:break-all; }
    /* Editorial hero: intentional left-column composition over the supplied artwork. */
    .hero {
      box-sizing:border-box; position:relative; isolation:isolate; text-align:left;
      width:min(780px, 76%); margin:clamp(2rem,5vh,4.5rem) auto 3.2rem 3.2%;
      padding:clamp(2.4rem,5vw,4.2rem) clamp(1.8rem,4.2vw,3.6rem) clamp(2.2rem,4vw,3.2rem);
      border:1px solid rgba(197,210,212,.18); border-left:3px solid #D6A56C;
      border-radius:3px 12px 12px 3px;
      background:linear-gradient(112deg,rgba(16,29,44,.96) 0%,rgba(16,29,44,.91) 68%,rgba(20,36,58,.82) 100%);
      box-shadow:0 24px 70px rgba(0,0,0,.28); backdrop-filter:blur(7px); -webkit-backdrop-filter:blur(7px);
    }
    .hero-kicker { color:#B7D2CD; font-size:.72rem; letter-spacing:.21em; line-height:1.8; margin-bottom:1.15rem; }
    .hero-title {
      font-family:'Cormorant Garamond',Georgia,serif; font-size:clamp(3.25rem,5.4vw,5.15rem);
      font-weight:500; line-height:.96; letter-spacing:-.035em; margin:.1rem 0 .65rem;
      color:#FFFDF7; max-width:720px; text-wrap:balance;
      text-shadow:0 2px 18px rgba(0,0,0,.24);
    }
    .hero-subtitle { color:#E2B982; font-family:'Inter',sans-serif; font-size:.78rem; font-weight:700;
      letter-spacing:.29em; line-height:1.8; text-transform:uppercase; margin:.65rem 0 1.8rem; }
    .hero-quote { color:#F5F2EB; font-family:'Cormorant Garamond',Georgia,serif;
      font-size:clamp(1.55rem,2.1vw,1.9rem); font-style:italic; font-weight:500;
      line-height:1.38; max-width:630px; margin:0; text-shadow:0 2px 12px rgba(0,0,0,.35); }
    .hero-attribution { color:#B7D2CD; font-family:'Inter',sans-serif; font-size:.68rem;
      font-weight:600; letter-spacing:.13em; line-height:1.8; text-transform:uppercase; margin-top:1.35rem; }
    /* Consistent contrast across controls, captions, tables and secondary copy. */
    .stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] p, [data-testid="stText"] { color:#DCE4E5; }
    .stCaption, small, [data-testid="stCaptionContainer"] p { color:#C5D2D4 !important; }
    .stMarkdown strong, .stMarkdown b { color:#FFFDF7; }
    .stMarkdown a, a { color:#E2B982 !important; text-decoration-thickness:1px; text-underline-offset:3px; }
    [data-testid="stDataFrame"] *, [data-testid="stTable"] * { color:#E4E9E8; }
    [data-testid="stTabs"] button { color:#C5D2D4 !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:#FFFDF7 !important; }
    .stButton > button, .stDownloadButton > button { background:var(--copper-deep); color:#F5F2EB; border:1px solid rgba(214,179,146,.35); border-radius:7px; padding:.52rem 1.25rem; font-weight:600; }
    .stButton > button:hover, .stDownloadButton > button:hover { background:var(--copper); color:#101D2C; border-color:var(--copper); }
    input, textarea, [data-baseweb="input"], [data-baseweb="select"] > div { background-color:#1B2C3B !important; color:var(--ivory) !important; border-color:rgba(214,203,184,.25) !important; }
    [data-baseweb="popover"], [data-baseweb="menu"] { background:#1B2C3B !important; }
    [role="option"], [role="listbox"] * { color:var(--ivory) !important; }
    [data-testid="stExpander"] { background:rgba(27,44,59,.92); border:1px solid var(--line); border-radius:8px; }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color:var(--ivory) !important; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { background:rgba(27,44,59,.96); }
    [data-testid="stTabs"] button { color:var(--muted) !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:var(--ivory) !important; border-bottom-color:var(--copper) !important; }
    [data-testid="stAlert"] { background:rgba(27,44,59,.96); color:var(--paper); border:1px solid var(--line); }
    [data-testid="stProgress"] > div > div { background:var(--copper); }
    hr { border-color:var(--line); }
    #MainMenu, footer { visibility:hidden; }
    header[data-testid="stHeader"] { background:rgba(16,29,44,.28); }
    @media (max-width: 900px) {
      .hero { width:92%; margin:2rem auto 2.5rem 0; padding:2.5rem 2rem; }
      .hero-title { font-size:clamp(2.8rem,8vw,4rem); }
    }
    @media (max-width: 600px) {
      h1 {font-size:2.35rem !important;}
      .hero { width:100%; margin:1.2rem 0 2rem; padding:2rem 1.35rem 1.8rem; border-radius:3px 9px 9px 3px; }
      .hero-kicker {font-size:.62rem; letter-spacing:.14em;}
      .hero-title {font-size:2.65rem; line-height:1.02;}
      .hero-subtitle {font-size:.68rem; letter-spacing:.2em; margin:.45rem 0 1.2rem;}
      .hero-quote {font-size:1.48rem; line-height:1.38;}
      .hero-attribution {font-size:.59rem; letter-spacing:.09em;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Preserve the user's supplied PNG as the full-app photographic background.
# Keep neurometric_hero_background.png beside app.py in the GitHub repository.
_HERO_BG_PATH = Path(__file__).with_name("neurometric_hero_background.png")
if _HERO_BG_PATH.exists():
    _hero_b64 = base64.b64encode(_HERO_BG_PATH.read_bytes()).decode("ascii")
    st.markdown(
        f"<style>.stApp{{background-image:linear-gradient(115deg,rgba(8,16,19,.48),rgba(8,16,19,.30) 58%,rgba(8,16,19,.20)),"
        f"url(data:image/png;base64,{_hero_b64});background-size:cover;background-position:center;"
        f"background-attachment:fixed;background-repeat:no-repeat;}}</style>",
        unsafe_allow_html=True,
    )
else:
    st.warning("Background image not found: add neurometric_hero_background.png beside app.py.")


# =============================================================================
# 3. CONSTANTS
# =============================================================================

SECTIONS = [
    "01 · Home", "02 · Write Your Story", "03 · Your Profile",
    "04 · Media Coding Game", "05 · Story Library", "06 · Intervention Simulator",
    "07 · Global Pulse", "08 · Evidence Library", "09 · Research Lab",
    "10 · Media Observatory", "11 · Validation Protocol",
    "12 · Global Framework", "13 · Ethics & Methodology",
]

# v5.0 modules
SECTIONS += ["14 · NLP Benchmark", "15 · Survey Design", "16 · Validation & Governance", "17 · Evidence & Lived Experience"]

INSTRUMENTS = [
    {"code": "MHLS", "name": "Mental Health Literacy Scale", "items": 35, "factors": 1,
     "measures": "Knowledge and recognition of mental health problems",
     "source": "O'Connor & Casey (2015)", "status": "Peer-reviewed"},
    {"code": "RIBS", "name": "Reported and Intended Behaviour Scale", "items": 8, "factors": 2,
     "measures": "Reported and intended social behaviour toward people with mental illness",
     "source": "Evans-Lacko et al. (2011)", "status": "Peer-reviewed"},
    {"code": "PSOSH", "name": "Perceptions of Stigmatization by Others for Seeking Help", "items": 5, "factors": 1,
     "measures": "Anticipated stigmatization from others when seeking help",
     "source": "Vogel et al. (2009)", "status": "Peer-reviewed"},
    {"code": "MHSAS", "name": "Mental Help Seeking Attitudes Scale", "items": 9, "factors": 1,
     "measures": "General attitudes toward seeking professional help",
     "source": "Hammer et al. (2018)", "status": "Peer-reviewed"},
    {"code": "ISMI", "name": "Internalized Stigma of Mental Illness Scale", "items": 29, "factors": 5,
     "measures": "Internalized stigma",
     "source": "Boyd Ritsher et al. (2003)", "status": "Peer-reviewed"},
    {"code": "ATMHPS", "name": "Attitudes Towards Mental Health Problems Scale", "items": None, "factors": None,
     "measures": "Shame-focused attitudes (internal, external and reflected shame); not established as an Azerbaijani validated instrument",
     "source": "Original attribution and Azerbaijani 2026 record require verification",
     "status": "UNVALIDATED — factor structure varies by language; Azerbaijani preprint not verified"},
]

MEDIA_CODEBOOK = [
    {"code": "M01", "name": "Violence frame", "focus": "Stigma",
     "definition": "Associates mental health with violence or aggression."},
    {"code": "M02", "name": "Dangerousness", "focus": "Stigma",
     "definition": "Portrays individuals as dangerous or unpredictable."},
    {"code": "M03", "name": "Blame / weakness", "focus": "Stigma",
     "definition": "Frames distress as personal weakness or moral failure."},
    {"code": "M04", "name": "Sensationalism", "focus": "Style",
     "definition": "Uses alarmist, exaggerated, or clickbait framing."},
    {"code": "M05", "name": "Recovery", "focus": "Anti-stigma",
     "definition": "Depicts recovery, management, or constructive adaptation."},
    {"code": "M06", "name": "Human experience", "focus": "Anti-stigma",
     "definition": "Centers lived experience and personal voice."},
    {"code": "M07", "name": "Agency", "focus": "Anti-stigma",
     "definition": "Shows individuals exercising agency and choice."},
    {"code": "M08", "name": "Help-seeking", "focus": "Help-seeking",
     "definition": "Provides realistic information about support options."},
    {"code": "M09", "name": "Support", "focus": "Help-seeking",
     "definition": "Highlights family, peer, or institutional support."},
    {"code": "M10", "name": "Respectful language", "focus": "Anti-stigma",
     "definition": "Uses respectful, person-centered terminology."},
]

EVIDENCE_LIBRARY = [
    {"n": 1, "title": "Interventions to Reduce Mental Health Stigma in Young People",
     "url": "https://doi.org/10.1001/jamanetworkopen.2024.54730",
     "authors": "Crockett, M. A., et al.", "year": 2025,
     "meta": "Systematic review · 97 included studies · 43,852 people aged 10–24; pooled models used 74 studies",
     "level": "high",
     "key_finding": "Across 97 included studies (43,852 people aged 10–24); three-level meta-analyses used 74 studies and found short-term improvements in stigma-related outcomes; social-contact approaches had greater effects on stigma-related behaviours than educational approaches."},
    {"n": 2, "title": "Does Storytelling Reduce Stigma? A Meta-Analytic View of Narrative Persuasion on Stigma Reduction",
     "url": "https://doi.org/10.1080/01973533.2022.2039657",
     "authors": "Zhuang, J. & Guidry, A.", "year": 2022,
     "meta": "Meta-analysis · 46 effect sizes from 40 articles",
     "level": "high",
     "key_finding": "Narratives showed a small stigma-reduction effect; first-person narratives were more effective."},
    {"n": 3, "title": "Digital Empowerment in Mental Health: A Meta-Analysis of Internet-Based Interventions for Enhancing Mental Health Literacy",
     "url": "https://doi.org/10.1016/j.ijchp.2024.100489",
     "authors": "Chen, Q., Zhao, Z., Bao, J., et al.", "year": 2024,
     "meta": "Meta-analysis · 29 studies · 11,582 participants",
     "level": "high",
     "key_finding": "Immediate improvements were reported in knowledge, stigma and help-seeking outcomes; several effects were not sustained at follow-up."},
    {"n": 4, "title": "The Picture of Mental Health/Illness in the Printed Media in Three Central European Countries",
     "url": "https://doi.org/10.1080/10810730.2011.571341",
     "authors": "Nawková, L., Nawka, A., Adámková, T., et al.", "year": 2012,
     "meta": "Cross-national content analysis · 450 articles · 3 countries",
     "level": "med",
     "key_finding": "Over half of articles contained stigmatizing framing. Significant cross-country differences."},
    {"n": 5, "title": "Co-design of Baatcheet, a Peer-Supported, Web-Based Storytelling Intervention for Young People in India",
     "url": "https://doi.org/10.1017/gmh.2024.148",
     "authors": "Gonsalves, P. P., Mittal, D., Aluria, S., et al.", "year": 2024,
     "meta": "Co-design study · youth advisory group N=11 · workshops N=42",
     "level": "med",
     "key_finding": "Documents participatory co-design of a youth storytelling platform; it is a development study, not an efficacy trial."},
    {"n": 6, "title": "Selfie Videos to Reduce Stigma and Increase Treatment Seeking Among Youths",
     "url": "https://doi.org/10.1176/appi.ps.20220168",
     "authors": "Amsalem, D., Jankowski, S. E., Pagdon, S., et al.", "year": 2023,
     "meta": "Two RCTs · N = 895 young adults and 637 adolescents",
     "level": "high",
     "key_finding": "Within-group baseline-to-follow-up change: d = 0.31–0.76 (Study 1) and 0.13–0.47 (Study 2); not between-group effects."},
    {"n": 7, "title": "Perceived Barriers and Facilitators to Mental Health Help-Seeking",
     "url": "https://doi.org/10.1186/1471-244X-10-113",
     "authors": "Gulliver, A., Griffiths, K. M., Christensen, H.", "year": 2010,
     "meta": "Systematic review · 22 studies",
     "level": "high",
     "key_finding": "Top barriers: stigma, low symptom recognition, self-reliance preference, uncertainty."},
    {"n": 8, "title": "The Effect of Web-Based Educational Interventions on Mental Health Literacy, Stigma and Help-Seeking Intentions/Attitudes in Young People",
     "url": "https://doi.org/10.1186/s12888-023-05143-7",
     "authors": "Nazari, A., Garmaroudi, G., Foroushani, A. R., et al.", "year": 2023,
     "meta": "Meta-analysis · 20 studies",
     "level": "high",
     "key_finding": "Literacy improves; stigma and help-seeking CIs cross zero — knowledge alone is insufficient."},
    {"n": 9, "title": "PICMIN Media Coding Instrument",
     "authors": "PICMIN research group — instrument record; full citation to verify", "year": 2012,
     "meta": "Coding instrument · source-level reliability details require verification",
     "level": "med",
     "key_finding": "Potential codebook reference. Do not repeat a reliability coefficient until the original instrument and coding study are located and checked."},
    {"n": 10, "title": "A New Podcast for Reducing Stigma Against People Living With Complex Mental Health Issues: Co-design Study",
     "url": "https://doi.org/10.2196/44412",
     "authors": "Carrotte, E., Hopgood, F., Blanchard, M., et al.", "year": 2023,
     "meta": "Co-design study · survey N=629 · focus groups N=25 · committee N=10",
     "level": "med",
     "key_finding": "Participants informed a lived-experience podcast design; impact on attitudes required subsequent evaluation."},
    {"n": 11, "title": "Mass Media Interventions for Reducing Mental Health-Related Stigma",
     "url": "https://doi.org/10.1002/14651858.CD009453.pub2",
     "authors": "Clement, S., Lassman, F., Barley, E., et al.", "year": 2013,
     "meta": "Systematic review",
     "level": "high",
     "key_finding": "Across 22 studies, mass-media interventions may reduce prejudice, but evidence for effects on discrimination was insufficient; overall evidence quality was low."},
    {"n": 12, "title": "Psychometric Validation of the Azerbaijani ATMHPS (n = 946)",
     "authors": "Shahhuseynbayova, N., et al.", "year": 2026,
     "meta": "OSF preprint · N = 946 · bibliographic record not independently verified",
     "level": "med",
     "key_finding": "Do not treat as an established validated instrument until the preprint, dataset, scoring guide and psychometric results are independently checked."},
]
LEVEL_LABEL = {"high": "Peer-reviewed review / meta-analysis / RCT", "med": "Primary study / co-design / instrument / preprint"}
LEVEL_COLOR = {"high": "#8EB6B0", "med": "#D6A56C"}

QUIZ_ITEMS = [
    {"id": "q1", "text": "I hesitate to tell others when I am struggling emotionally.", "dim": "disclosure"},
    {"id": "q2", "text": "If I saw a therapist, my family might not accept it.", "dim": "family"},
    {"id": "q3", "text": "I would be comfortable working with someone who has a mental health condition.",
     "dim": "social_distance", "reverse": True},
    {"id": "q4", "text": "Seeking psychological help is a sign of weakness.",
     "dim": "help_attitude", "reverse": True},
    {"id": "q5", "text": "I feel I know enough about mental health conditions.", "dim": "literacy"},
    {"id": "q6", "text": "Media mostly presents mental health in a negative light.", "dim": "media_awareness"},
    {"id": "q7", "text": "Society is prejudiced against people with mental health conditions.",
     "dim": "media_awareness"},
    {"id": "q8", "text": "If I struggled, I would seek professional help.", "dim": "help_attitude"},
]
QUIZ_SCALE = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
QUIZ_VALUES = {label: i + 1 for i, label in enumerate(QUIZ_SCALE)}
QUIZ_DIMENSIONS = {
    "disclosure": "Disclosure concern", "family": "Family concern",
    "social_distance": "Social distance", "help_attitude": "Help-seeking attitude",
    "literacy": "Mental health literacy", "media_awareness": "Media awareness",
}

STORY_THEME_KEYWORDS = {
    "Silence / Disclosure": ["silence", "silent", "didn't tell", "never told", "kept quiet", "hid", "hide",
                             "couldn't say", "withheld", "secret", "afraid to say",
                             "danışmadım", "demədim", "gizlət", "sirr", "susdum", "sükut"],
    "Family pressure": ["family", "father", "mother", "parents", "brother", "sister", "my mom", "my dad",
                        "household", "ailə", "ata", "ana ", "valideyn", "qardaş", "bacı", "evdə"],
    "Stigma": ["stigma", "shame", "ashamed", "judged", "laughed", "mocked", "society",
               "rejected", "humiliated", "disgrace", "weak", "discriminated", "outcast",
        "stereotype", "stereotypes", "dangerous", "unpredictable", "lazy", "personal weakness",
        "personal failures", "helpless victims", "fear", "misunderstanding", "suffering",
               "alienated", "devalued", "stereotyped",
               "utan", "ayıb", "qınad", "məsxərə", "zəif", "cəmiyyət", "damğa"],
    "Help-seeking": ["therapist", "therapy", "help", "psychologist", "psychiatrist", "counselor",
                     "counsellor", "clinic", "support", "treatment", "doctor", "reached out",
                     "GP", "psychotherapy", "counselling", "helpline", "hotline",
                     "psixoloq", "psixiatr", "terapevt", "kömək", "həkim", "müalicə", "məsləhət", "dəstək"],
    "Media influence": ["social media", "instagram", "facebook", "news", "headline", "post", "media",
                        "tiktok", "youtube", "twitter", "television", "tv", "programs", "portrayals",
                "sosial şəbəkə", "xəbər", "paylaşım"],
    "Work / School": ["work", "job", "university", "college", "school", "exam", "stress", "burnout",
                      "focus", "class", "teacher", "boss",
                      "iş", "universitet", "məktəb", "imtahan", "müəllim", "müdir", "stres"],
    "Physical symptoms": ["sleep", "can't sleep", "appetite", "headache", "tired", "exhausted", "energy",
                          "pain", "heart", "breath", "panic",
                          "yuxu", "iştah", "baş ağrı", "yorğun", "ürək", "nəfəs", "panika"],
    "Hope / Recovery": ["better", "recovered", "recovery", "hope", "improved", "started", "light",
                        "safe", "healing", "forward", "resilient", "coping", "manageable", "thriving",
                        "ümid", "sağal", "yaxşılaş", "irəli", "rahatlad"],
}

POSITIVE_WORDS = {"good", "happy", "hope", "hopeful", "love", "support", "supported", "recovered",
                  "strong", "light", "solution", "calm", "safe", "grateful", "better", "healing",
                  "relief", "proud"}
NEGATIVE_WORDS = {"bad", "pain", "fear", "afraid", "alone", "lonely", "hard", "heavy", "anxious",
                  "sad", "hopeless", "tired", "shame", "stuck", "scared", "worthless", "exhausted",
                  "panic"}

POSITIVE_STEMS_AZ = ("ümid", "sevin", "xoşbəxt", "sağal", "dəstək", "rahat", "yaxşı", "güclü",
                     "minnətdar", "arxayın", "inamlı", "şükür", "xoşbəxtlik")
NEGATIVE_STEMS_AZ = ("qorx", "kədər", "tənha", "yorğun", "ağır", "ümidsiz", "narahat", "üzgün",
                     "utan", "pis", "bezmiş", "təlaş", "həyəcan", "sıxıntı", "ürkək", "çəkin",
                     "cəsarətsiz")

NEGATION_CUES = {"not", "never", "no", "didn't", "don't", "doesn't", "wasn't", "isn't", "aren't",
                 "deyil", "heç", "heç vaxt", "yox"}

# Transparent context/framing lexicons. These rules are exploratory, not a trained NLP model.
STIGMA_PHRASES = [
    "dangerous", "unpredictable", "violent", "personal weakness", "sign of weakness",
    "moral failure", "personal failure", "personal failures", "lazy", "helpless victim", "helpless victims",
    "burden on society", "can't be trusted", "cannot be trusted", "crazy",
    "mentally unstable", "threat to society", "danger to others", "weak-minded",
    "attention seeking", "attention-seeking", "shameful", "disgrace",
    "təhlükəli", "qeyri-sabit", "zorakı", "şəxsi zəiflik", "tənbəl", "ayıb",
    "rüsvayçılıq", "cəmiyyətə yük"
]
ANTI_STIGMA_CUES = [
    "stereotype", "stereotypes", "stereotyping", "reinforce stigma", "reinforces stigma",
    "challenge stigma", "reduce stigma", "against stigma", "stigmatizing", "stigmatising",
    "misunderstanding", "public fear", "rather than", "instead of", "does not reflect",
    "do not reflect", "not representative", "avoid reducing", "respectful",
    "person-centered", "person-centred", "lived experience", "diverse personal experiences",
    "evidence-based conversation", "evidence based conversation", "should include",
    "should avoid", "should not portray", "not helpless", "empowerment", "agency",
    "recovery", "normalize help-seeking", "stereotip", "stiqma", "damğalama",
    "hörmətli", "yaşanmış təcrübə", "yanlış təsəvvür", "qorxu",
    "dəstək almağı normallaşdır"
]
STIGMA_ENDORSEMENT_PATTERNS = [
    r"\b(?:people|individuals) with (?:schizophrenia|depression|bipolar disorder|mental illness|mental health conditions?|a mental health condition) (?:are|can be|tend to be) (?:dangerous|violent|unpredictable|lazy|weak)\b",
    r"\b(?:schizophrenics|the mentally ill) are (?:dangerous|violent|unpredictable)\b",
    r"\bseeking (?:therapy|psychological help|mental health support) is a sign of weakness\b",
    r"\bmental illness is (?:a )?(?:personal failure|moral failure|weakness)\b",
    r"\b(?:psixi xəstələr|şizofreniyalı insanlar) (?:təhlükəlidir|zorakıdır)\b",
]
STIGMA_CRITIQUE_PATTERNS = [
    r"\b(?:portray|portrays|portrayed|describe|describes|described|label|labels|labelled|labeled)\b.{0,100}\b(?:dangerous|violent|unpredictable|lazy|weak|helpless)\b",
    r"\b(?:reinforce|reinforces|reinforcing|strengthen|strengthens|strengthening)\b.{0,80}\b(?:stereotype|stereotypes|stigma|fear)\b",
    r"\b(?:not|never|does not|do not|doesn't|don't)\b.{0,60}\b(?:dangerous|violent|unpredictable|lazy|weak|helpless)\b",
    r"\b(?:stereotype|stereotypes|stigma|misunderstanding|fear)\b.{0,100}\b(?:challenge|critic|reduce|avoid|counter|reinforce|strengthen)\w*\b",
]
POSITIVE_LEXICON = {
    "hope", "hopeful", "support", "supported", "help", "helpful", "recovered",
    "recovery", "strong", "safe", "grateful", "better", "healing", "relief",
    "empathy", "empathetic", "respectful", "meaningful", "contribute", "courage",
    "positive", "understand", "understanding", "acceptance", "inclusive", "care",
    "ümid", "dəstək", "kömək", "sağalma", "hörmət", "empatiya", "qəbul", "qayğı"
}
NEGATIVE_LEXICON = {
    "pain", "fear", "afraid", "alone", "lonely", "hard", "anxious", "sad",
    "hopeless", "tired", "shame", "scared", "worthless", "exhausted", "panic",
    "weakness", "lazy", "failure", "dangerous", "unpredictable", "violence",
    "stigma", "stereotype", "misunderstanding", "suffering", "discrimination",
    "qorxu", "kədər", "tənha", "yorğun", "ümidsiz", "utanc", "zəiflik", "təhlükə"
}


CRISIS_PHRASES = [
    "suicide", "suicidal", "kill myself", "end my life", "end it all", "want to die",
    "self-harm", "self harm", "hurt myself",
    "intihar", "özümü öldür", "ölmək istəyirəm", "yaşamaq istəmirəm", "həyatıma son",
]

CODING_HEADLINES = [
    {"id": "h1", "country": "TR",
     "title": "“Schizophrenic attacks neighbor — is anyone safe?”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 1, "M02": 1, "M03": 0, "M04": 1, "M05": 0, "M06": 0, "M07": 0, "M08": 0, "M09": 0, "M10": 0},
     "explanation": "Violence + dangerousness + sensationalism. No personal voice."},
    {"id": "h2", "country": "AZ",
     "title": "“Living with depression: ‘Asking for help is courage’”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 0, "M02": 0, "M03": 0, "M04": 0, "M05": 1, "M06": 1, "M07": 1, "M08": 1, "M09": 0, "M10": 1},
     "explanation": "Personal voice, help-seeking encouraged, respectful language."},
    {"id": "h3", "country": "GE",
     "title": "“Stressed youth told: ‘Just pull yourself together’”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 0, "M02": 0, "M03": 1, "M04": 0, "M05": 0, "M06": 0, "M07": 0, "M08": 0, "M09": 0, "M10": 0},
     "explanation": "Problem framed as personal weakness (blame frame)."},
    {"id": "h4", "country": "AZ",
     "title": "“University opens mental health support center for students”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 0, "M02": 0, "M03": 0, "M04": 0, "M05": 1, "M06": 0, "M07": 0, "M08": 1, "M09": 1, "M10": 1},
     "explanation": "Recovery, help-seeking, and support frames."},
    {"id": "h5", "country": "TR",
     "title": "“Famous actor dies by suicide: family declines to comment”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 0, "M02": 0, "M03": 0, "M04": 1, "M05": 0, "M06": 0, "M07": 0, "M08": 0, "M09": 0, "M10": 0},
     "explanation": "Sensationalism; no personal voice; no help resources."},
    {"id": "h6", "country": "AZ",
     "title": "“Panic attack survivor: ‘If I had support, I wouldn't have been so scared’”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 0, "M02": 0, "M03": 0, "M04": 0, "M05": 1, "M06": 1, "M07": 1, "M08": 0, "M09": 1, "M10": 1},
     "explanation": "Personal voice, recovery, support — respectful language."},
    {"id": "h7", "country": "GE",
     "title": "“Anxiety rising among youth: what do experts say?”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 0, "M02": 0, "M03": 0, "M04": 0, "M05": 0, "M06": 0, "M07": 0, "M08": 1, "M09": 0, "M10": 1},
     "explanation": "Balanced tone, help-seeking encouraged."},
    {"id": "h8", "country": "TR",
     "title": "“Mentally ill man causes another accident — is the danger ongoing?”",
     "source": "Illustrative training item — not a sampled media headline",
     "gold": {"M01": 1, "M02": 1, "M03": 0, "M04": 1, "M05": 0, "M06": 0, "M07": 0, "M08": 0, "M09": 0, "M10": 0},
     "explanation": "Violence, dangerousness, sensationalism, stigmatizing language."},
]

COMPOSITE_STORIES = [
    {"title": "The silence at home", "theme": "Silence / Disclosure",
     "label": "Composite narrative — not a real individual",
     "text": "I never told my family. For them, it was just ‘being moody’. My grades were fine, but I couldn't sleep at night. One day a teacher asked, ‘Are you okay?’ I didn't answer. A year later, I learned the university had a counseling service. After my first appointment, I realized I had been carrying this alone for years."},
    {"title": "Stigma at work", "theme": "Stigma",
     "label": "Composite narrative — not a real individual",
     "text": "When I admitted I was burned out, my manager said, ‘It's just stress, take a break.’ But it wasn't just stress. I couldn't sleep for weeks, I lost focus. One day I wrote to HR. They connected me with a counselor. My family still doesn't know — I'm afraid they'd call me ‘weak’."},
    {"title": "Media and self-recognition", "theme": "Media influence",
     "label": "Composite narrative — not a real individual",
     "text": "On social media I shared ‘positive vibes only’, but at night I couldn't sleep. One day an acquaintance shared her own story — she had felt the same way. For the first time I realized I wasn't alone. That post was the biggest support I had ever received. Eventually, I started speaking out too."},
    {"title": "After telling my mother", "theme": "Family pressure",
     "label": "Composite narrative — not a real individual",
     "text": "My father used to say, ‘Men don't cry’. So I learned not to cry — inside. At 26 I told my mother for the first time that I needed help. She was silent. A week later she called: ‘Let's go somewhere together.’ That day I opened a therapist's door for the first time. My father still doesn't know, but my mother does — and for me, that's enough."},
]

RELATED_SOURCES = {
    "Silence / Disclosure": [2, 7, 12], "Family pressure": [2, 7, 12], "Stigma": [1, 2, 4, 11],
    "Help-seeking": [1, 3, 7], "Media influence": [3, 4, 8], "Work / School": [1, 7],
    "Physical symptoms": [7], "Hope / Recovery": [1, 2, 10],
}


# =============================================================================
# 4. STATISTICAL FUNCTIONS
# =============================================================================

def _cronbach_alpha_legacy(df_items: pd.DataFrame) -> Tuple[Optional[float], int, int]:
    num = df_items.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    k, n = num.shape[1], num.shape[0]
    if k < 2 or n < 3:
        return None, n, k
    item_vars = num.var(axis=0, ddof=1)
    total_var = num.sum(axis=1).var(ddof=1)
    if total_var <= 0 or np.isnan(total_var):
        return None, n, k
    alpha = (k / (k - 1.0)) * (1.0 - float(item_vars.sum()) / float(total_var))
    return round(float(alpha), 4), int(n), int(k)


def cronbach_alpha_with_ci(
    df: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> Tuple[Optional[float], Optional[float], Optional[float], int, int]:
    alpha, n, k = cronbach_alpha(df)
    if alpha is None:
        return None, None, None, n, k
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = df.sample(n=n, replace=True, random_state=int(rng.integers(0, 10**6)))
        a, _, _ = cronbach_alpha(sample)
        if a is not None:
            boots.append(a)
    if not boots:
        return alpha, None, None, n, k
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return alpha, round(float(lo), 4), round(float(hi), 4), n, k


def mcdonald_omega_approx(df_items: pd.DataFrame) -> Optional[float]:
    """Not estimated: a valid omega requires a defensible factor model."""
    return None


def omega_with_ci(
    df: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    omega = mcdonald_omega_approx(df)
    if omega is None:
        return None, None, None
    rng = np.random.default_rng(seed)
    n = len(df.dropna(how="any"))
    boots = []
    for _ in range(n_boot):
        sample = df.sample(n=n, replace=True, random_state=int(rng.integers(0, 10**6)))
        o = mcdonald_omega_approx(sample)
        if o is not None:
            boots.append(o)
    if not boots:
        return omega, None, None
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return omega, round(float(lo), 4), round(float(hi), 4)


def cohens_d_ci(g1: np.ndarray, g2: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return None, None, None
    s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    pooled = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if pooled <= 0:
        return None, None, None
    d = float((np.mean(g1) - np.mean(g2)) / pooled)
    se = math.sqrt((n1 + n2) / (n1 * n2) + (d ** 2) / (2.0 * (n1 + n2)))
    return round(d, 4), round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)


def paired_dz_ci(diff: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    n = len(diff)
    if n < 2:
        return None, None, None
    sd = diff.std(ddof=1)
    if sd <= 0:
        return None, None, None
    dz = float(diff.mean() / sd)
    se = math.sqrt(1.0 / n + dz ** 2 / (2.0 * n))
    return round(dz, 4), round(dz - 1.96 * se, 4), round(dz + 1.96 * se, 4)


def paired_ttest(before: np.ndarray, after: np.ndarray) -> Dict[str, Any]:
    b = np.asarray(before, dtype=float)
    a = np.asarray(after, dtype=float)
    mask = ~(np.isnan(b) | np.isnan(a))
    b, a = b[mask], a[mask]
    if not HAS_SCIPY or len(b) < 2:
        return {"available": False}
    t, p = sp_stats.ttest_rel(b, a)
    return {"available": True, "t": round(float(t), 4), "p": round(float(p), 4), "n": int(len(b))}


def krippendorff_alpha_nominal(data: np.ndarray) -> Optional[float]:
    data = np.asarray(data, dtype=float)
    values = sorted({v for row in data for v in row if not np.isnan(v)})
    if len(values) < 2:
        return None
    idx_map = {v: i for i, v in enumerate(values)}
    V = len(values)
    coincidence = np.zeros((V, V))
    for row in data:
        codings = [v for v in row if not np.isnan(v)]
        m = len(codings)
        if m < 2:
            continue
        for i, v1 in enumerate(codings):
            for j, v2 in enumerate(codings):
                if i != j:
                    coincidence[idx_map[v1], idx_map[v2]] += 1 / (m - 1)
    n_c = coincidence.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return None
    observed = (coincidence.sum() - np.trace(coincidence)) / n
    expected = sum(n_c[c] * n_c[k] for c in range(V) for k in range(V) if c != k) / (n * (n - 1))
    if expected == 0:
        return None
    return round(float(1 - observed / expected), 4)


def cohens_kappa(a: pd.Series, b: pd.Series) -> Dict[str, Any]:
    df = pd.DataFrame({"a": a.astype(str).str.strip(), "b": b.astype(str).str.strip()})
    df = df[(df["a"] != "") & (df["b"] != "")]
    n = len(df)
    if n < 2:
        return {"available": False, "n": n, "kappa": None, "po": None,
                "reason": "Need ≥ 2 paired ratings."}
    cats = sorted(set(df["a"]).union(set(df["b"])))
    po = float((df["a"] == df["b"]).mean())
    if len(cats) < 2:
        return {"available": True, "n": n, "kappa": None, "po": round(po, 4),
                "reason": "Single category present."}
    pe = sum(float((df["a"] == c).mean()) * float((df["b"] == c).mean()) for c in cats)
    denom = 1.0 - pe
    kappa = (po - pe) / denom if abs(denom) > 1e-12 else None
    return {"available": True, "n": n,
            "kappa": round(kappa, 4) if kappa is not None else None,
            "po": round(po, 4), "pe": round(pe, 4),
            "reason": "Computed from paired ratings."}


def welch_ttest(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not HAS_SCIPY or len(a) < 2 or len(b) < 2:
        return {"available": False}
    t, p = sp_stats.ttest_ind(a, b, equal_var=False)
    return {"available": True, "t": round(float(t), 4), "p": round(float(p), 4)}


def mann_whitney(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not HAS_SCIPY or len(a) < 2 or len(b) < 2:
        return {"available": False}
    try:
        u, p = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
        return {"available": True, "U": round(float(u), 2), "p": round(float(p), 4)}
    except ValueError:
        return {"available": False}


def wilcoxon_signed(diff: np.ndarray) -> Dict[str, Any]:
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    if not HAS_SCIPY or len(diff) < 2 or np.all(diff == 0):
        return {"available": False}
    try:
        w, p = sp_stats.wilcoxon(diff)
        return {"available": True, "W": round(float(w), 2), "p": round(float(p), 4)}
    except ValueError:
        return {"available": False}


def power_curve(d: float, ns: List[int], alpha: float = 0.05) -> pd.DataFrame:
    nd = NormalDist()
    z_a = nd.inv_cdf(1 - alpha / 2)
    rows = []
    for n in ns:
        ncp = d * math.sqrt(n / 2)
        power = 1 - nd.cdf(z_a - ncp) + nd.cdf(-z_a - ncp)
        rows.append({"n_per_arm": n, "power": power})
    return pd.DataFrame(rows)


def sample_size_two_arm(d: float, alpha: float = 0.05, power: float = 0.80) -> int:
    nd = NormalDist()
    z_a, z_b = nd.inv_cdf(1 - alpha / 2), nd.inv_cdf(power)
    return int(math.ceil(((z_a + z_b) ** 2) * 2 / (d ** 2)))


def apply_reverse_scoring(df: pd.DataFrame, cols: List[str], smin: int, smax: int) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = (smin + smax) - pd.to_numeric(out[c], errors="coerce")
    return out


def interpret_d(d: Optional[float]) -> str:
    if d is None:
        return "—"
    a = abs(d)
    return "trivial" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def interpret_alpha(a: Optional[float]) -> str:
    if a is None:
        return "—"
    for cut, lab in [(0.5, "unacceptable"), (0.6, "poor"), (0.7, "questionable"),
                     (0.8, "acceptable"), (0.9, "good")]:
        if a < cut:
            return lab
    return "excellent"


def interpret_kappa(k: Optional[float]) -> str:
    if k is None:
        return "—"
    for cut, lab in [(0.0, "poor"), (0.20, "slight"), (0.40, "fair"),
                     (0.60, "moderate"), (0.80, "substantial")]:
        if k < cut:
            return lab
    return "almost perfect"


def warn_if_cross_country(df: pd.DataFrame, outcome: str) -> None:
    if "country" in df.columns and df["country"].nunique() > 1:
        st.warning(
            f"`{outcome}` üzrə ölkələr arası müqayisə etməzdən əvvəl "
            "configural → metric → scalar measurement invariance testlərini aparın. "
            "Scalar invariance olmadan latent orta dəyərləri müqayisə etmək olmaz."
        )


# =============================================================================
# 5. HELPERS
# =============================================================================

def esc(val: Any) -> str:
    return html.escape(str(val))


def sha256_text_legacy(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_df(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def build_artifact_report(name: str, payload: Dict[str, Any], raw: str) -> Dict[str, Any]:
    return {
        "artifact_name": name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "app_version": APP_VERSION,
        "author": AUTHOR_NAME,
        "sha256_raw": sha256_text(raw),
        "payload": payload,
    }


def load_csv_bytes(raw: bytes, label: str = "upload.csv") -> pd.DataFrame:
    last_err = ""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception as exc:
            last_err = f"{enc}: {exc}"
    raise ValueError(f"Could not read {label} ({last_err}).")


def info_box(text: str) -> None:
    st.markdown(f'<div class="info-box">{text}</div>', unsafe_allow_html=True)


def danger_box(text: str) -> None:
    st.markdown(f'<div class="danger-box">{text}</div>', unsafe_allow_html=True)


def success_box(text: str) -> None:
    st.markdown(f'<div class="success-box">{text}</div>', unsafe_allow_html=True)


def pull_quote(text: str) -> None:
    st.markdown(f'<div class="pull-quote">“{text}”</div>', unsafe_allow_html=True)


def xai_box(html_text: str) -> None:
    st.markdown(f'<div class="xai-box">{html_text}</div>', unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white", font_family="Inter",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=20, r=20, t=40, b=20),
        colorway=[BRAND["teal"], BRAND["amber"], BRAND["navy"], BRAND["danger"]],
    )
    return fig


def synth_banner(text: str = "SYNTHETIC / ILLUSTRATIVE DATA — not real participants") -> None:
    st.markdown(
        f'<div style="background:#D6A56C;color:white;padding:.65rem 1.1rem;border-radius:8px;'
        f'font-size:.84rem;font-weight:600;margin:1rem 0;">⚠ {esc(text)}</div>',
        unsafe_allow_html=True,
    )


def section_header(kicker: str, title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="kicker">{esc(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f"*{subtitle}*")


def method_note(text: str) -> None:
    st.caption(f"🔬 **Methodological note:** {text}")


def crisis_notice() -> None:
    danger_box(
        "<strong>If you are in immediate danger or thinking about ending your life, "
        "please contact your local emergency number now.</strong><br>"
        "<br><strong>Azərbaycan:</strong> 112 (national emergency number; verify local service scope before relying on it)<br>"
        "<strong>Türkiye:</strong> 112<br>"
        "<strong>International:</strong> "
        '<a href="https://findahelpline.com" target="_blank" style="color:#C47D72;">findahelpline.com</a>'
        "<br><br>This platform is educational and cannot provide crisis support."
    )


def fmt(x: Optional[float], nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# =============================================================================
# 6. SYNTHETIC DATA
# =============================================================================

def get_synthetic_survey_df() -> pd.DataFrame:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    rows = []
    for i in range(1, 9):
        group = "Intervention" if i <= 4 else "Control"
        country = ["AZ", "TR", "GE"][i % 3]
        age = "18-24" if i % 2 else "25-29"
        t0_stigma = rng.normal(4.5, 0.3)
        t0_help = rng.normal(3.2, 0.4)
        if group == "Intervention":
            t1_stigma = t0_stigma - rng.normal(0.55, 0.2)
            t1_help = t0_help + rng.normal(0.45, 0.2)
        else:
            t1_stigma = t0_stigma - rng.normal(0.10, 0.15)
            t1_help = t0_help + rng.normal(0.08, 0.15)
        for wave, stigma, help_score in [("T0", t0_stigma, t0_help), ("T1", t1_stigma, t1_help)]:
            rows.append({
                "response_id": f"SYN_{i:03d}", "age_group": age, "country": country,
                "survey_wave": wave, "group": group,
                "stigma_score": round(float(stigma), 2),
                "help_intent_score": round(float(help_score), 2),
            })
    return pd.DataFrame(rows).sort_values(["survey_wave", "response_id"]).reset_index(drop=True)


# =============================================================================
# 7. STORY ANALYSIS ENGINE
# =============================================================================

def norm_text(text: str) -> str:
    return str(text).replace("İ", "i").replace("’", "'").lower()


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s\-().]{7,}\d(?!\w)")
DATE_LIKE_RE = re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b")
SOCIAL_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{3,30}")
ADDRESS_RE = re.compile(
    r"\b\d{1,4}\s+(street|st\.|avenue|ave\.|road|rd\.|küçə|prospekt|döngə)\b",
    re.IGNORECASE,
)


def _detect_pii_legacy(text: str) -> List[str]:
    found = []
    if EMAIL_RE.search(text):
        found.append("email address")
    text_no_dates = DATE_LIKE_RE.sub(" ", text)
    if PHONE_RE.search(text_no_dates):
        found.append("phone number")
    if SOCIAL_HANDLE_RE.search(text):
        found.append("social media handle")
    if ADDRESS_RE.search(text):
        found.append("postal address")
    return found


def detect_crisis_legacy(text: str) -> bool:
    t = norm_text(text)
    return any(p in t for p in CRISIS_PHRASES)



def _sentence_spans_legacy(text: str) -> List[Tuple[int, int, str]]:
    """Return sentence spans while retaining original character offsets."""
    return [
        (m.start(), m.end(), m.group(0).strip())
        for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", text, flags=re.UNICODE)
        if m.group(0).strip()
    ]


def _phrase_hits(text: str, phrases: List[str]) -> List[Dict[str, Any]]:
    """Find whole-phrase matches and retain the sentence as inspectable evidence."""
    normalized = norm_text(text)
    hits: List[Dict[str, Any]] = []
    spans = _sentence_spans(text)
    for phrase in sorted(set(phrases), key=len, reverse=True):
        p = norm_text(phrase)
        pattern = re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)")
        for match in pattern.finditer(normalized):
            sentence = next(
                (s for a, b, s in spans if a <= match.start() < b),
                text[max(0, match.start()-70):min(len(text), match.end()+70)]
            )
            hits.append({
                "phrase": phrase,
                "start": match.start(),
                "end": match.end(),
                "context": sentence[:280]
            })
    unique = {(h["phrase"], h["start"]): h for h in hits}
    return sorted(unique.values(), key=lambda h: h["start"])


def _count_lexical_tone(words: List[str]) -> Tuple[int, int]:
    """A transparent lexical balance; not a validated sentiment model."""
    pos = sum(1 for w in words if w in POSITIVE_LEXICON)
    neg = sum(1 for w in words if w in NEGATIVE_LEXICON)
    return pos, neg


def _analyze_story_text_v3(text: str) -> Dict[str, Any]:
    """
    Transparent rule-based exploratory analysis.

    Separates stigma-expression presence, apparent author stance, and broad lexical tone.
    It does not infer diagnosis, personal risk, intent, or clinical state.
    """
    raw = str(text or "")
    t = norm_text(raw)
    words = re.findall(r"[\w']+", t, flags=re.UNICODE)
    n_words = len(words)
    spans = _sentence_spans(raw)
    n_sentences = max(1, len(spans))

    theme_hits: Dict[str, int] = {}
    theme_evidence: Dict[str, List[str]] = {}
    for theme, kws in STORY_THEME_KEYWORDS.items():
        hits = _phrase_hits(raw, kws)
        if hits:
            theme_hits[theme] = len(hits)
            theme_evidence[theme] = [
                f'{h["phrase"]} — “{h["context"]}”' for h in hits[:8]
            ]

    stigma_hits = _phrase_hits(raw, STIGMA_PHRASES)
    anti_hits = _phrase_hits(raw, ANTI_STIGMA_CUES)
    endorsement_hits: List[Dict[str, str]] = []
    critique_hits: List[Dict[str, str]] = []
    for pattern in STIGMA_ENDORSEMENT_PATTERNS:
        for m in re.finditer(pattern, t, flags=re.IGNORECASE):
            endorsement_hits.append({
                "phrase": m.group(0),
                "context": next((s for a, b, s in spans if a <= m.start() < b), raw[:280])
            })
    for pattern in STIGMA_CRITIQUE_PATTERNS:
        for m in re.finditer(pattern, t, flags=re.IGNORECASE):
            critique_hits.append({
                "phrase": m.group(0),
                "context": next((s for a, b, s in spans if a <= m.start() < b), raw[:280])
            })

    stigma_present = bool(stigma_hits or endorsement_hits)
    critical_evidence = len(anti_hits) + len(critique_hits)
    if not stigma_present:
        stigma_direction = "no explicit stigma cue detected"
    elif endorsement_hits and len(endorsement_hits) > critical_evidence:
        stigma_direction = "potentially endorsing"
    elif critical_evidence:
        stigma_direction = "critical / anti-stigma"
    else:
        stigma_direction = "mentioned; stance unclear"

    if stigma_present:
        theme_hits["Stigma"] = max(
            theme_hits.get("Stigma", 0), len(stigma_hits) + len(endorsement_hits)
        )
        theme_evidence["Stigma"] = [
            f'{h["phrase"]} — “{h["context"]}”'
            for h in (stigma_hits + endorsement_hits)[:10]
        ]
    if critical_evidence:
        theme_hits["Anti-stigma / Empowerment"] = critical_evidence
        theme_evidence["Anti-stigma / Empowerment"] = [
            f'{h["phrase"]} — “{h["context"]}”'
            for h in (anti_hits + critique_hits)[:10]
        ]

    pos, neg = _count_lexical_tone(words)
    tone_score = round((pos + 1) / (pos + neg + 2) * 100, 1)
    if pos > 0 and neg > 0:
        tone_label = "mixed"
    elif pos == 0 and neg == 0:
        tone_label = "neutral / insufficient lexical evidence"
    elif tone_score >= 60:
        tone_label = "positive lexical balance"
    elif tone_score <= 40:
        tone_label = "negative lexical balance"
    else:
        tone_label = "mixed lexical balance"

    if stigma_present and critical_evidence > len(endorsement_hits):
        author_stance = "critical of stigma / supportive of inclusion"
    elif len(endorsement_hits) > critical_evidence:
        author_stance = "potentially endorsing stigmatizing claims"
    elif stigma_present:
        author_stance = "unclear from rule-based evidence"
    elif anti_hits:
        author_stance = "supportive / inclusive framing; no stigma cue detected"
    else:
        author_stance = "no clear stigma-related stance detected"

    return {
        "n_words": n_words, "n_chars": len(raw), "n_unique": len(set(words)),
        "n_sentences": n_sentences,
        "avg_words_per_sentence": round(n_words / n_sentences, 1),
        "themes": theme_hits, "theme_evidence": theme_evidence,
        "tone": tone_label, "tone_score": tone_score,
        "tone_measure": "smoothed lexical polarity balance; not validated sentiment",
        "positive_hits": pos, "negative_hits": neg,
        "stigma_present": stigma_present,
        "stigma_direction": stigma_direction,
        "stigma_evidence": stigma_hits + endorsement_hits,
        "anti_stigma_evidence": anti_hits + critique_hits,
        "author_stance": author_stance,
        "crisis": detect_crisis(raw),
        "reading_seconds": max(15, int(n_words / 200 * 60)),
        "sha256": sha256_text(raw),
        "method": "transparent phrase/keyword heuristics; human review required",
    }


# =============================================================================
# =============================================================================
# v4.0 SCIENTIFIC ENGINE — overrides the legacy v3.2 text-analysis functions
# =============================================================================
# =============================================================================
# v9.3 — CONSOLIDATED SINGLE-FILE RESEARCH PROTOTYPE
# Everything below is intentionally embedded in this app.py; no local module imports.
# =============================================================================
from bisect import bisect_left
from difflib import SequenceMatcher
from types import SimpleNamespace
import urllib.parse
import urllib.request


import numpy as np
import pandas as pd

try:
    from scipy import stats as sps
    HAS_SCIPY = True
except Exception:  # pragma: no cover
    sps = None
    HAS_SCIPY = False

ENGINE_VERSION = "7.0"

# =============================================================================
# A. TEXT ENGINE
# =============================================================================

_FOLD = str.maketrans({"ə": "e", "ı": "i", "ö": "o", "ü": "u", "ş": "s", "ç": "c", "ğ": "g",
                       "’": "'", "‘": "'", "`": "'", "–": "-", "—": "-"})


def fold(text: Any) -> str:
    """Lower-case and fold Azerbaijani diacritics so 'təhlükəli' == 'tehlukeli' (users often omit them)."""
    return str(text or "").replace("İ", "i").lower().translate(_FOLD)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _term_pattern(term: str) -> str:
    stem = term.endswith("*")
    body = re.escape(fold(term.rstrip("*"))).replace(r"\ ", r"\s+")
    if stem:
        return rf"(?<![a-z0-9]){body}[a-z0-9]*"
    return rf"(?<![a-z0-9]){body}(?:s|es|ed|d|ing)?(?![a-z0-9])"


def _build(terms: Sequence[str]) -> "re.Pattern[str]":
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile("|".join(f"(?:{_term_pattern(t)})" for t in ordered))


# ---- Theme lexicons ('*' = prefix stem, used for Azerbaijani agglutination) --------------------
THEME_TERMS: Dict[str, List[str]] = {
    "Silence / Disclosure": [
        "silence", "silent", "didn't tell", "did not tell", "never told", "never tell", "kept quiet",
        "kept it to myself", "kept it secret", "hid", "hide", "hiding", "couldn't say", "could not say",
        "withheld", "secret", "afraid to say", "never talked", "didn't talk", "bottled up",
        "danismadim", "demedim", "gizlet*", "sirr*", "susdum", "sukut*", "danisa bilmedim"],
    "Family pressure": [
        "family", "father", "mother", "parents", "brother", "sister", "my mom", "my dad", "mom", "dad",
        "household", "grandmother", "grandfather", "relatives",
        "aile*", "ata", "atam", "atama", "atami", "ana", "anam", "anama", "anami", "valideyn*",
        "qardas*", "baci*", "evde"],
    "Stigma": [
        "stigma", "shame", "ashamed", "judged", "laughed at", "mocked", "society", "rejected", "humiliated",
        "disgrace", "discriminated", "discrimination", "outcast", "stereotype", "stereotypes", "labelled",
        "labeled", "prejudice", "alienated", "bullied", "weak",
        "utan*", "ayib*", "qinad*", "mesxere*", "zeif*", "cemiyyet*", "damga*", "stiqma*"],
    "Help-seeking": [
        "therapist", "therapy", "psychologist", "psychiatrist", "counselor", "counsellor", "counseling",
        "counselling", "clinic", "treatment", "reached out", "asked for help", "ask for help", "seek help",
        "sought help", "get help", "getting help", "seeking help", "helpline", "hotline", "doctor",
        "medication", "support group", "psychotherapy", "mental health support", "professional help",
        "professional support", "seeking professional support", "seek professional support",
        "mental health professional", "help-seeking", "help seeking", "support from a professional",
        "psixoloq*", "psixiatr*", "terapevt*", "terapiya*", "komek isteyi*", "komek istedi*", "hekim*",
        "mualice*", "meslehet*"],
    "Media influence": [
        "social media", "instagram", "facebook", "news", "headline", "tiktok", "youtube", "twitter",
        "television", "tv", "media", "portrayal", "newspaper", "reddit", "online",
        "sosial sebeke*", "xeber*", "paylasim*", "medya", "televiziya*"],
    "Work / School": [
        "at work", "workplace", "my job", "job", "manager", "boss", "coworker", "colleague", "university",
        "college", "school", "exam", "teacher", "professor", "burnout", "burned out", "deadline",
        "universitet*", "mekteb*", "imtahan*", "muellim*", "mudir*", "stres*", "is yeri*", "isde"],
    "Physical symptoms": [
        "sleep", "can't sleep", "couldn't sleep", "insomnia", "appetite", "headache", "exhausted", "fatigue",
        "tired", "pain", "panic", "palpitation", "heart racing", "heart was racing", "chest", "breath",
        "nausea", "trembling", "yuxu*", "istah*", "bas agri*", "yorgun*", "urek*", "nefes*", "panika*"],
    "Hope / Recovery": [
        "recovery", "recovered", "feel better", "felt better", "getting better", "got better", "improved",
        "improve", "hope", "hopeful", "healing", "heal", "healed", "forward", "resilient", "coping",
        "manageable", "thriving", "turning point", "not alone", "wasn't alone",
        "umid*", "sagal*", "yaxsilas*", "ireli", "rahatlad*"],
}
THEME_RX = {k: _build(v) for k, v in THEME_TERMS.items()}
# Crisis / distress is a separate safety theme, never a stigma label.
NEGATION_SENSITIVE_THEMES = {"Hope / Recovery"}

# ---- Stigma expressions -------------------------------------------------------------------------
# Generic terms only count in a mental-health context (sentence, first-person, document, or endorsement pattern).
STIGMA_GENERIC = [
    "dangerous", "unpredictable", "violent", "lazy", "laziness", "weak", "weakness", "weak-minded",
    "sign of weakness", "personal weakness", "moral failure", "personal failure", "personal failures",
    "crazy", "insane", "psycho", "mentally unstable", "threat to society", "danger to others",
    "attention seeking", "attention-seeking", "helpless victim", "burden on society", "cannot be trusted",
    "can't be trusted", "freak", "nuts",
    "tehlukeli*", "qeyri-sabit*", "zorak*", "sexsi zeiflik*", "zeif*", "tenbel*", "rusvay*",
    "cemiyyete yuk", "deli*"]
# Self-directed shame vocabulary: meaningful without extra context.
STIGMA_SELF = ["ashamed", "shameful", "disgrace", "a burden", "burden", "worthless", "pathetic",
               "utan*", "ayib*"]
STIGMA_GENERIC_RX = _build(STIGMA_GENERIC)
STIGMA_SELF_RX = _build(STIGMA_SELF)

MH_CONTEXT_RX = re.compile(
    r"(?<![a-z0-9])(?:mental\w*|illness\w*|depress\w*|anxi\w*|schizo\w*|bipolar|psych\w*|therap\w*|"
    r"counsel\w*|disorder\w*|stigma\w*|medication|panic|burnout|suicid\w*|patient\w*|ptsd|ocd|"
    r"psix\w*|ruhi\w*|terapiya\w*|xeste\w*|depressiya\w*)(?![a-z0-9])")
FIRST_PERSON = {"i", "i'm", "im", "i've", "i'd", "i'll", "me", "my", "myself", "mine",
                "men", "menim", "mene", "meni", "ozum", "ozumu", "ozume", "ozumde", "ozumun"}

ENDORSE_RX = [re.compile(p) for p in [
    r"\b(?:people|persons|individuals|those|patients|folks)\b[^.!?]{0,60}?\b(?:are|is|tend to be|are always|"
    r"are usually|are all)\s+(?:so |very |just |all )?(?:dangerous|violent|unpredictable|lazy|weak|crazy|"
    r"insane|unstable|a burden|burdens|a threat|shameful)\b",
    r"\b(?:the mentally ill|mentally ill people|crazy people|schizophrenics|psychos)\s+"
    r"(?:are|is|should|cannot|can't|will never|always)\b",
    r"\b(?:seeking|asking for|getting)\s+(?:therapy|psychological help|mental health support|help|counsell?ing)"
    r"\s+(?:is|means)\s+(?:a\s+)?(?:sign of weakness|shameful|a disgrace|for (?:the )?weak(?: people)?|weakness)\b",
    r"\b(?:therapy|counsell?ing|medication|psychiatrists?)\s+(?:is|are)\s+"
    r"(?:for (?:the )?(?:weak|crazy)(?: people)?|shameful|a waste)\b",
    r"\bmental (?:illness|health problems?|disorders?|health issues?)\s+(?:is|are)\s+(?:a\s+)?"
    r"(?:personal failure|moral failure|weakness|laziness|an excuse|attention seeking)\b",
    r"\b(?:psixi|ruhi) xestel\w*\s+(?:tehlukeli|zorak|tenbel)\w*",
    r"\b(?:psixoloqa|terapevte|psixiatra|hekime)\s+(?:getmek|muraciet etmek)\s+(?:zeiflik|ayib|utancverici)",
    r"\bkomek\w*\s+(?:istemek|axtarmaq)\s+(?:zeiflik|ayib)\w*",
]]
CRITIQUE_RX = re.compile(
    r"\b(?:stereotyp\w*|myths?|misconceptions?|misconceived|wrongly|wrong to|unfair\w*|untrue|not true|false(?:ly)?|"
    r"prejudice\w*|stigmati[sz]\w*|stigma|label+ed|labell?ing|portray\w*|depict\w*|reinforc\w*|challeng\w*|"
    r"harmful|damaging|offensive|discriminat\w*|no evidence|no proof|research (?:shows?|suggests?)|"
    r"evidence (?:shows?|suggests?)|not (?:all|every|everyone|everybody)|"
    r"stereotip\w*|stiqma\w*|yanlis\w*|yalan\w*|mif\w*|edaletsiz\w*|cemiyyet\w*|xeber\w*|"
    r"(?:media|news|headlines?)\b)"
    r"|\b(?:(?:my|his|her|their|our)\s+\w+|he|she|they|people|others|everyone|someone|some|society|friends?|"
    r"family|relatives?|manager|boss|teacher|doctor|neighbou?rs?)\s+(?:also\s+|always\s+|often\s+|still\s+)?"
    r"(?:said|says|say|told|tell|claimed|claims|believed?|believes|thought|think|thinks|called|calls|"
    r"assumed?|assumes|labell?ed|treated|saw|see)\b")
NOT_ALL_RX = re.compile(r"\bnot (?:all|every|everyone|everybody)\b")
ANTI_STIGMA_CUES = [
    "stereotype", "stereotypes", "reinforce stigma", "reinforces stigma", "challenge stigma", "reduce stigma",
    "against stigma", "stigmatizing", "stigmatising", "misunderstanding", "public fear", "does not reflect",
    "not representative", "respectful", "person-centered", "person-centred", "lived experience",
    "should avoid", "should not portray", "not helpless", "empowerment", "agency", "recovery",
    "normalize help-seeking", "stereotip*", "stiqma*", "damgalama*", "hormetli", "yasanmis tecrube*",
    "yanlis tesevvur*"]
ANTI_RX = _build(ANTI_STIGMA_CUES)

NEG_EN = {"not", "never", "no", "none", "nothing", "without", "hardly", "nobody", "hec"}
NEG_POST = {"deyil", "yox"}

POS_EN = {"hope", "hopeful", "support", "supported", "helpful", "recovered", "recovery", "strong", "safe",
          "grateful", "better", "healing", "relief", "empathy", "respectful", "meaningful", "courage", "positive",
          "understanding", "acceptance", "inclusive", "care", "calm", "proud", "love", "happy", "good", "improved"}
NEG_EN_LEX = {"pain", "fear", "afraid", "alone", "lonely", "hard", "anxious", "sad", "hopeless", "tired",
              "shame", "scared", "worthless", "exhausted", "panic", "failure", "stigma", "suffering",
              "discrimination", "heavy", "stuck", "bad", "ashamed"}
POS_AZ = ("umid", "sevin", "xosbext", "sagal", "destek", "rahat", "yaxsi", "guclu", "minnetdar", "arxayin",
          "inamli", "sukur", "komek", "hormet", "empatiya", "qayg")
NEG_AZ = ("qorx", "keder", "tenha", "yorgun", "agir", "umidsiz", "narahat", "uzgun", "utan", "pis", "bezmis",
          "telas", "heyecan", "sixinti", "urkek", "cekin", "cesaretsiz", "zeif")
TOKEN_RE = re.compile(r"[a-z0-9']+")

# ---- Crisis ----------------------------------------------------------------------------------------
CRISIS_TERMS = [
    "suicide", "suicidal", "kill myself", "killing myself", "end my life", "ending my life", "end it all",
    "ending it all", "want to die", "wanna die", "wish i were dead", "wish i was dead", "better off dead",
    "don't want to live", "do not want to live", "no reason to live", "take my own life", "self-harm",
    "self harm", "hurt myself", "harm myself", "cut myself", "cutting myself", "not wake up",
    "want to disappear", "thought about disappearing", "thought that disappearing would make everything easier",
    "disappearing would make everything easier", "wish i wasn't here", "can't go on", "cannot go on", "no point in living",
    "no point in going on", "give up on life", "nobody would miss me", "better without me",
    "intihar*", "ozumu oldur*", "olmek isteyirem", "olmek isteyirdim", "yasamaq istemirem",
    "yasamaq istemirdim", "heyatima son", "ozume zerer", "ozumu kes*",
    "i want to end my life", "i am going to kill myself", "i plan to kill myself",
    "i might kill myself", "i am suicidal", "i feel suicidal", "wish i could die",
    "wish i could disappear", "never wake up", "not wake up tomorrow", "no reason to stay alive",
    "hurt myself on purpose", "self injure", "end my existence", "take my life",
    "ozume qesd", "ozume qesd etmek", "ozume zerer vermek", "ozume zerer vermek isteyirem",
    "ozumu oldurmek isteyirem", "ozumu oldurmek fikri", "heyatima son vermek",
    "heyatima son vermek isteyirem", "artiq yasamaq istemirem", "yasamaq ucun sebebim yoxdur",
    "oyanmaq istemirem", "daha yasamaq istemirem", "yox olmaq isteyirem"]
CRISIS_RX = _build(CRISIS_TERMS)
CRISIS_FALSE_RX = re.compile(r"die (?:laughing|of embarrassment|of boredom)")
CRISIS_INFO_RX = re.compile(
    r"\b(?:prevention|rates?|statistics|study|studies|research|news|reported|hotline|awareness|media|guidelines?|"
    r"policy|percent|according|film|movie|series|article|documentary|conference)\b|%")
CRISIS_INHERENT_FP = ("myself", "my own", "my life", "isteyirem", "istemirem", "isteyirdim", "istemirdim",
                      "ozum", "heyatima", "ozume", "without me", "miss me", "wasn't here")

# ---- PII ---------------------------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{3,30}")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DATE_RE = re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b")
NUM_RUN_RE = re.compile(r"(?<![\w])\+?\d[\d\s\-().]{6,}\d(?!\w)")
ADDR_RE = re.compile(
    r"\b\d{1,4}\s+(?:[A-Za-zƏəÖöÜüŞşÇçĞğİı'.]+\s+){0,3}(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|"
    r"küçəsi|kucesi|prospekti)\b"
    r"|\b(?:küçəsi|kucesi|küç|prospekti|prospekt|mkr|məhəllə|mehelle)\.?\s*\d{1,4}\b", re.IGNORECASE)
NAME_INTRO_RE = re.compile(r"(?i:my name is|i am called|call me|adım|adim|mənim adım|menim adim)\s+[A-ZƏÖÜŞÇĞİ][a-zəöüşçğıi]+|\bI am\s+[A-Z][a-z]{2,20}\b")


def detect_pii(text: str) -> List[str]:
    t = str(text or "")
    found: List[str] = []
    if EMAIL_RE.search(t):
        found.append("email address")
    if URL_RE.search(t):
        found.append("web link")
    no_dates = DATE_RE.sub(" ", t)
    phone = card = False
    for m in NUM_RUN_RE.finditer(no_dates):
        s = m.group(0).strip()
        if re.fullmatch(r"\d{4}\s*[-–]\s*\d{4}", s):  # year range
            continue
        digits = re.sub(r"\D", "", s)
        if 9 <= len(digits) <= 15:
            phone = True
        elif 16 <= len(digits) <= 19:
            card = True
    if phone:
        found.append("phone number")
    if card:
        found.append("long ID / card-like number")
    if HANDLE_RE.search(t):
        found.append("social media handle")
    if ADDR_RE.search(t):
        found.append("postal address")
    if NAME_INTRO_RE.search(t):
        found.append("self-introduced name")
    return found


def _assess_crisis_legacy(text: str) -> Dict[str, Any]:
    """High-recall language screen; not a suicide-risk assessment or diagnosis.

    Levels describe textual framing only. A first-person phrase may still be quoted,
    fictional, historical, or otherwise not a current disclosure.
    """
    raw = str(text or "")
    matches: List[Dict[str, Any]] = []
    for _, _, sentence in _sentence_spans(raw):
        fs = fold(sentence)
        if CRISIS_FALSE_RX.search(fs):
            fs = CRISIS_FALSE_RX.sub(" ", fs)
        quoted_or_reported = bool(re.search(
            r"\b(?:said|says|told|wrote|writes|reported|reports|quoted|according to|my friend|my brother|my sister|he said|she said|they said)\b",
            fs)) or bool(re.search(r"[\"“”‘’'].*[\"“”‘’']", sentence))
        informational = bool(CRISIS_INFO_RX.search(fs))
        toks = set(TOKEN_RE.findall(fs))
        has_first_person = (bool(toks & FIRST_PERSON) or bool(re.search(
            r"\b(?:i|i'm|im|i've|i'd|i'll|me|my|myself|men|menim|ozum|ozumu|ozume)\b", fs))
            or any(marker in fs for marker in CRISIS_INHERENT_FP))
        for m in CRISIS_RX.finditer(fs):
            if quoted_or_reported or informational:
                level = "informational"
            elif re.search(r"\b(?:thought\s+about\s+disappearing|thought\s+that\s+disappearing|disappearing\s+would\s+make\s+everything\s+easier)\b", fs, re.I):
                # Ambiguous passive distress is surfaced cautiously; it is not
                # interpreted as explicit intent, plan, or imminent risk.
                level = "possible"
            elif has_first_person:
                level = "first_person"
            else:
                level = "possible"
            matches.append({"phrase": m.group(0), "level": level, "context": sentence[:240],
                            "quoted_or_reported": quoted_or_reported})
    order = {"first_person": 3, "possible": 2, "informational": 1}
    level = max((m["level"] for m in matches), key=lambda x: order[x]) if matches else "none"
    return {"flagged": bool(matches), "level": level, "matches": matches,
            "notice": "Textual signal only; not a diagnosis or estimate of imminent risk."}


def detect_crisis(text: str) -> bool:
    return assess_crisis(text)["flagged"]


def detect_language(text: str) -> str:
    raw = str(text or "")
    az = len(re.findall(r"[əğıöüşçƏĞİÖÜŞÇ]", raw))
    toks = TOKEN_RE.findall(fold(raw))
    az_words = sum(1 for t in toks if t in {"men", "ve", "bir", "ailem", "demedim", "ucun", "ile", "amma", "cox", "hec"})
    en_words = sum(1 for t in toks if t in {"the", "and", "i", "my", "was", "to", "of", "that", "it", "not"})
    az_score, en_score = az + az_words, en_words
    if az_score and en_score:
        return "mixed (az+en)"
    return "az" if az_score > en_score else "en" if en_score else "unknown"


# ---- Sentence machinery -------------------------------------------------------------------------------
def _sentence_spans(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0).strip())
            for m in re.finditer(r"[^.!?\n]+[.!?]*", text) if m.group(0).strip()]


def _neg_around(toks: List[Tuple[str, int, int]], starts: List[int], s: int, e: int, sent_f: str,
                window: int = 4) -> bool:
    idx = bisect_left(starts, s)
    before = [t[0] for t in toks[max(0, idx - window):idx]]
    j = bisect_left(starts, e)
    after = [t[0] for t in toks[j:j + 2]]
    pre = any(t in NEG_EN or (t.endswith("n't") and t != "can't") for t in before)
    post = any(t in NEG_POST for t in after)
    return pre or post or bool(NOT_ALL_RX.search(sent_f))


def _analyze_sentence(raw: str, doc_mh: bool = False) -> Dict[str, Any]:
    f = fold(raw)
    toks = [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(f)]
    starts = [t[1] for t in toks]
    tokset = {t[0] for t in toks}
    first_person = bool(tokset & FIRST_PERSON)
    mh_sent = bool(MH_CONTEXT_RX.search(f))
    endorse = [m.group(0) for rx in ENDORSE_RX for m in rx.finditer(f)]

    hits: List[Dict[str, Any]] = []
    for rx, generic in ((STIGMA_GENERIC_RX, True), (STIGMA_SELF_RX, False)):
        for m in rx.finditer(f):
            if generic and not (mh_sent or first_person or doc_mh or endorse):
                continue
            hits.append({"phrase": m.group(0), "start": m.start(), "end": m.end(),
                         "negated": _neg_around(toks, starts, m.start(), m.end(), f), "generic": generic})
    # de-duplicate overlapping hits (e.g. 'weak' inside 'sign of weakness')
    hits.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    clean: List[Dict[str, Any]] = []
    for h in hits:
        if not clean or h["start"] >= clean[-1]["end"]:
            clean.append(h)
    hits = clean

    critique = bool(CRITIQUE_RX.search(f))
    negated = bool(hits) and any(h["negated"] for h in hits)
    if not hits and not endorse:
        label, reason = "none", "no stigma expression"
    elif endorse and not negated and not critique:
        label, reason = "endorsing", "generalising / endorsing pattern"
    elif negated:
        label, reason = "critical_or_reported", "stigma term is negated"
    elif critique:
        label, reason = "critical_or_reported", "critique or reporting frame"
    elif first_person:
        label, reason = "self_referential", "first-person (internalised / anticipated)"
    else:
        label, reason = "unclear", "stigma term without stance cues"

    themes: Dict[str, List[str]] = {}
    negated_theme_hits: List[str] = []
    for theme, rx in THEME_RX.items():
        for m in rx.finditer(f):
            if theme in NEGATION_SENSITIVE_THEMES and _neg_around(toks, starts, m.start(), m.end(), f, 3):
                negated_theme_hits.append(f"{m.group(0)} (negated)")
                continue
            themes.setdefault(theme, []).append(m.group(0))

    pos = neg = 0
    for i, (tok, s, e) in enumerate(toks):
        is_pos = tok in POS_EN or (len(tok) >= 4 and tok.startswith(POS_AZ))
        is_neg = tok in NEG_EN_LEX or (len(tok) >= 4 and tok.startswith(NEG_AZ))
        if not (is_pos or is_neg):
            continue
        flipped = _neg_around(toks, starts, s, e, "", 2)
        if is_pos != flipped:
            pos += 1
        else:
            neg += 1
    anti = [m.group(0) for m in ANTI_RX.finditer(f)]
    return {"label": label, "reason": reason, "hits": hits, "endorse": endorse, "themes": themes,
            "negated_theme_hits": negated_theme_hits, "pos": pos, "neg": neg, "anti": anti,
            "first_person": first_person, "n_tokens": len(toks), "unique": tokset}


def sentence_stance(sentence: str, doc_mh: bool = False) -> str:
    """Public single-sentence classifier: none | endorsing | critical_or_reported | self_referential | unclear."""
    return _analyze_sentence(sentence, doc_mh)["label"]


def predict_themes(text: str) -> set:
    return {t for s in _sentence_spans(str(text or ""))
            for t, v in _analyze_sentence(s[2])["themes"].items() if v}


def _analyze_story_text_v4(text: str) -> Dict[str, Any]:
    """Drop-in replacement for the v3.2 function (superset of its keys)."""
    raw = str(text or "")
    spans = _sentence_spans(raw)
    n_sent = max(1, len(spans))
    doc_mh = bool(MH_CONTEXT_RX.search(fold(raw)))

    per = [(s, _analyze_sentence(s, doc_mh)) for _, _, s in spans]
    n_words = sum(a["n_tokens"] for _, a in per)
    uniq = set().union(*[a["unique"] for _, a in per]) if per else set()

    themes: Dict[str, int] = {}
    evidence: Dict[str, List[str]] = {}
    negated_hits: List[str] = []
    stigma_ev: List[Dict[str, str]] = []
    anti_ev: List[Dict[str, str]] = []
    stance_counts = {"endorsing": 0, "critical_or_reported": 0, "self_referential": 0, "unclear": 0}
    sentence_stances = []
    pos = neg = 0
    for s, a in per:
        pos, neg = pos + a["pos"], neg + a["neg"]
        negated_hits += a["negated_theme_hits"]
        for th, ms in a["themes"].items():
            themes[th] = themes.get(th, 0) + len(ms)
            evidence.setdefault(th, []).extend(f"{m} — “{s[:280]}”" for m in ms[:3])
        if a["label"] != "none":
            stance_counts[a["label"]] += 1
            phrases = [h["phrase"] for h in a["hits"]] + a["endorse"]
            for p in phrases[:3]:
                stigma_ev.append({"phrase": p, "context": s[:280], "stance": a["label"]})
            themes["Stigma"] = themes.get("Stigma", 0) + len(a["hits"]) + len(a["endorse"])
            evidence.setdefault("Stigma", []).extend(f"{p} — “{s[:280]}”" for p in phrases[:3])
        if a["label"] == "self_referential":
            themes["Self-stigma / Shame"] = themes.get("Self-stigma / Shame", 0) + 1
            evidence.setdefault("Self-stigma / Shame", []).append(f"first-person stigma — “{s[:280]}”")
        if a["anti"] or a["label"] == "critical_or_reported":
            themes["Anti-stigma / Empowerment"] = themes.get("Anti-stigma / Empowerment", 0) + 1
            for p in (a["anti"] or ["critical framing"])[:2]:
                anti_ev.append({"phrase": p, "context": s[:280]})
            evidence.setdefault("Anti-stigma / Empowerment", []).append(f"{(a['anti'] or ['critical framing'])[0]} — “{s[:280]}”")
        sentence_stances.append({"sentence": s[:300], "stance": a["label"], "reason": a["reason"]})
    evidence = {k: v[:8] for k, v in evidence.items()}

    n_e, n_c, n_s, n_u = (stance_counts[k] for k in ("endorsing", "critical_or_reported", "self_referential", "unclear"))
    stigma_present = (n_e + n_c + n_s + n_u) > 0
    if not stigma_present:
        direction = "no explicit stigma cue detected"
        stance = "supportive / inclusive framing; no stigma cue detected" if anti_ev else "no clear stigma-related stance detected"
    elif n_e and n_c:
        direction, stance = "mixed (endorsing and critical sentences)", "mixed — review sentence table"
    elif n_e:
        direction, stance = "potentially endorsing", "potentially endorsing stigmatizing claims"
    elif n_c:
        direction, stance = "critical / anti-stigma", "critical of stigma / supportive of inclusion"
    elif n_s:
        direction, stance = "self-directed (internalized / anticipated stigma)", "describes self-directed stigma (not endorsement of others)"
    else:
        direction, stance = "mentioned; stance unclear", "unclear from rule-based evidence"

    tone_score = round((pos + 1) / (pos + neg + 2) * 100, 1)
    if pos and neg:
        tone = "mixed"
    elif not pos and not neg:
        tone = "neutral / insufficient lexical evidence"
    else:
        tone = "positive lexical balance" if tone_score >= 60 else "negative lexical balance" if tone_score <= 40 else "mixed lexical balance"

    crisis = assess_crisis(raw)
    return {
        "n_words": n_words, "n_chars": len(raw), "n_unique": len(uniq), "n_sentences": n_sent,
        "avg_words_per_sentence": round(n_words / n_sent, 1), "themes": themes, "theme_evidence": evidence,
        "tone": tone, "tone_score": tone_score,
        "tone_measure": "negation-aware lexical polarity balance; not validated sentiment",
        "positive_hits": pos, "negative_hits": neg, "stigma_present": stigma_present,
        "stigma_direction": direction, "stigma_evidence": stigma_ev, "anti_stigma_evidence": anti_ev,
        "author_stance": stance, "crisis": crisis["flagged"], "crisis_assessment": crisis,
        "reading_seconds": max(15, int(n_words / 200 * 60)), "sha256": sha256_text(raw),
        "method": f"sentence-level rules v{ENGINE_VERSION} (negation, reporting frames, MH-context gating); human review required",
        "engine_version": ENGINE_VERSION, "language": detect_language(raw), "pii": detect_pii(raw),
        "sentence_stances": sentence_stances, "stance_counts": stance_counts, "negated_theme_hits": negated_hits,
    }


# =============================================================================
# B. PSYCHOMETRICS
# =============================================================================

def _complete(df: pd.DataFrame) -> np.ndarray:
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="any").to_numpy(dtype=float)


def _alpha_np(X: np.ndarray) -> Optional[float]:
    n, k = X.shape
    if k < 2 or n < 3:
        return None
    tv = X.sum(axis=1).var(ddof=1)
    if not tv > 0:
        return None
    return float(k / (k - 1.0) * (1.0 - X.var(axis=0, ddof=1).sum() / tv))


def cronbach_alpha(df_items: pd.DataFrame) -> Tuple[Optional[float], int, int]:
    X = _complete(df_items)
    a = _alpha_np(X) if X.size else None
    return (round(a, 4) if a is not None else None), X.shape[0] if X.size else 0, df_items.shape[1]


def alpha_ci_feldt(alpha: float, n: int, k: int, level: float = 0.95) -> Tuple[Optional[float], Optional[float]]:
    if not HAS_SCIPY or alpha is None or n < 3 or k < 2:
        return None, None
    g = 1 - level
    d1, d2 = n - 1, (n - 1) * (k - 1)
    lo = 1 - (1 - alpha) * sps.f.ppf(1 - g / 2, d1, d2)
    hi = 1 - (1 - alpha) * sps.f.ppf(g / 2, d1, d2)
    return round(float(lo), 4), round(float(hi), 4)


def bootstrap_stat(X: np.ndarray, fn, n_boot: int = 1000, seed: int = 42) -> Tuple[Optional[float], Optional[float]]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    vals = []
    for _ in range(n_boot):
        v = fn(X[rng.integers(0, n, n)])
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < max(20, n_boot // 5):
        return None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def alpha_report(df_items: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    X = _complete(df_items)
    a = _alpha_np(X) if X.size else None
    n, k = (X.shape if X.size else (0, df_items.shape[1]))
    out: Dict[str, Any] = {"alpha": None if a is None else round(a, 4), "n": n, "k": k}
    if a is None:
        return out
    out["feldt_ci"] = alpha_ci_feldt(a, n, k)
    out["boot_ci"] = bootstrap_stat(X, _alpha_np, n_boot, seed)
    return out


def item_analysis(df_items: pd.DataFrame) -> pd.DataFrame:
    num = df_items.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    rows = []
    for c in num.columns:
        rest = num.drop(columns=c)
        r = np.corrcoef(num[c], rest.sum(axis=1))[0, 1] if rest.shape[1] and num[c].std() > 0 else np.nan
        a_wo = _alpha_np(rest.to_numpy(float)) if rest.shape[1] >= 2 else None
        rows.append({"item": c, "mean": round(num[c].mean(), 3), "sd": round(num[c].std(ddof=1), 3),
                     "corrected_item_total_r": None if np.isnan(r) else round(float(r), 3),
                     "alpha_if_deleted": None if a_wo is None else round(a_wo, 4)})
    return pd.DataFrame(rows)


def one_factor_paf(R: np.ndarray, max_iter: int = 1000, tol: float = 1e-7) -> np.ndarray:
    p = R.shape[0]
    try:
        h = 1 - 1 / np.diag(np.linalg.inv(R))
    except np.linalg.LinAlgError:
        h = np.full(p, 0.5)
    h = np.clip(h, 0.05, 0.995)
    lam = np.sqrt(h)
    for _ in range(max_iter):
        Rr = R.copy()
        np.fill_diagonal(Rr, h)
        w, v = np.linalg.eigh(Rr)
        lam = v[:, -1] * math.sqrt(max(w[-1], 1e-12))
        h_new = np.clip(lam ** 2, 0.005, 0.995)
        if np.max(np.abs(h_new - h)) < tol:
            h = h_new
            break
        h = h_new
    if lam.sum() < 0:
        lam = -lam
    return np.clip(lam, -0.995, 0.995)


def omega_total(X: np.ndarray) -> Optional[float]:
    if X.shape[0] < 10 or X.shape[1] < 3 or np.any(X.std(axis=0) == 0):
        return None
    lam = one_factor_paf(np.corrcoef(X, rowvar=False))
    s = lam.sum() ** 2
    return float(s / (s + np.sum(1 - lam ** 2)))


def omega_report(df_items: pd.DataFrame, n_boot: int = 500, seed: int = 42) -> Dict[str, Any]:
    X = _complete(df_items)
    if X.size == 0 or X.shape[1] < 3:
        return {"omega": None}
    w = omega_total(X)
    if w is None:
        return {"omega": None}
    lam = one_factor_paf(np.corrcoef(X, rowvar=False))
    return {"omega": round(w, 4), "boot_ci": bootstrap_stat(X, omega_total, n_boot, seed),
            "loadings": np.round(lam, 3).tolist(), "n_negative_loadings": int((lam < 0).sum()),
            "assumption": "omega_total from a one-factor PAF model; valid only if unidimensionality holds (see parallel analysis)"}


def parallel_analysis(df_items: pd.DataFrame, n_sims: int = 200, seed: int = 42, pct: float = 95) -> Dict[str, Any]:
    X = _complete(df_items)
    X = X[:, X.std(axis=0) > 0] if X.size else X
    if X.size == 0 or X.shape[1] < 3 or X.shape[0] < 10:
        return {"n_factors": None}
    n, k = X.shape
    obs = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    rng = np.random.default_rng(seed)
    sims = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, k)), rowvar=False)))[::-1]
                     for _ in range(n_sims)])
    thr = np.percentile(sims, pct, axis=0)
    nf = 0
    for o, t in zip(obs, thr):
        if o > t:
            nf += 1
        else:
            break
    return {"n_factors": nf, "observed": obs.round(3).tolist(), "threshold": thr.round(3).tolist(), "n": n, "k": k}


def tucker_phi(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(x * y) / math.sqrt(np.sum(x ** 2) * np.sum(y ** 2)))


def invariance_screen(df_items: pd.DataFrame, groups: pd.Series, min_n: int = 30) -> pd.DataFrame:
    """SCREENING ONLY: per-group alpha, omega and Tucker phi of one-factor loadings vs the largest group.
    Does not replace multi-group CFA (configural -> metric -> scalar; Putnick & Bornstein 2016)."""
    num = df_items.apply(pd.to_numeric, errors="coerce")
    ok = num.notna().all(axis=1) & groups.notna()
    num, g = num[ok], groups[ok].astype(str)
    sizes = g.value_counts()
    ref = sizes.index[0] if len(sizes) else None
    loads = {}
    rows = []
    for grp, n in sizes.items():
        X = num[g == grp].to_numpy(float)
        if n < min_n or np.any(X.std(axis=0) == 0):
            rows.append({"group": grp, "n": int(n), "alpha": None, "omega": None, "phi_vs_ref": None,
                         "screen": f"n < {min_n} or constant item — not assessed"})
            continue
        loads[grp] = one_factor_paf(np.corrcoef(X, rowvar=False))
        rows.append({"group": grp, "n": int(n), "alpha": round(_alpha_np(X), 3), "omega": round(omega_total(X), 3),
                     "phi_vs_ref": None, "screen": ""})
    for r in rows:
        if r["group"] in loads and ref in loads:
            phi = tucker_phi(loads[ref], loads[r["group"]])
            r["phi_vs_ref"] = round(phi, 3)
            r["screen"] = ("reference" if r["group"] == ref else
                           "good similarity (>= .95)" if phi >= .95 else
                           "fair (.85–.94) — test metric invariance" if phi >= .85 else
                           "poor (< .85) — do NOT compare groups")
    return pd.DataFrame(rows)


# =============================================================================
# C. INFERENCE
# =============================================================================

def _clean(a: Any) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[~np.isnan(a)]


def hedges_g_ci(g1: Any, g2: Any, level: float = 0.95) -> Dict[str, Optional[float]]:
    a, b = _clean(g1), _clean(g2)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return {"d": None, "g": None, "lo": None, "hi": None}
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp <= 0:
        return {"d": None, "g": None, "lo": None, "hi": None}
    d = (a.mean() - b.mean()) / sp
    J = 1 - 3 / (4 * (n1 + n2) - 9)
    g = J * d
    se = math.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
    z = sps.norm.ppf(1 - (1 - level) / 2) if HAS_SCIPY else 1.96
    return {"d": round(d, 4), "g": round(g, 4), "lo": round(g - z * se, 4), "hi": round(g + z * se, 4)}


def _g_only(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    n1, n2 = len(a), len(b)
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return None if sp <= 0 else (1 - 3 / (4 * (n1 + n2) - 9)) * (a.mean() - b.mean()) / sp


def compare_groups(g1: Any, g2: Any, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    a, b = _clean(g1), _clean(g2)
    out: Dict[str, Any] = {"n1": len(a), "n2": len(b)}
    if len(a) < 2 or len(b) < 2:
        return out
    out.update({"mean1": float(a.mean()), "mean2": float(b.mean()), "sd1": float(a.std(ddof=1)),
                "sd2": float(b.std(ddof=1))})
    out.update(hedges_g_ci(a, b))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        v = _g_only(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
        if v is not None:
            bs.append(v)
    if bs:
        out["boot_ci"] = tuple(round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5]))
    if HAS_SCIPY:
        t, p = sps.ttest_ind(a, b, equal_var=False)
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        out.update({"welch_t": round(float(t), 4), "welch_df": round(float(df), 2), "welch_p": float(p)})
        try:
            u, pm = sps.mannwhitneyu(a, b, alternative="two-sided")
            out.update({"mw_U": float(u), "mw_p": float(pm), "prob_superiority": round(float(u) / (len(a) * len(b)), 4)})
        except ValueError:
            pass
    return out


def paired_summary(diff: Any) -> Dict[str, Any]:
    d = _clean(diff)
    n = len(d)
    if n < 2 or d.std(ddof=1) <= 0:
        return {"n": n}
    dz = d.mean() / d.std(ddof=1)
    se = math.sqrt(1 / n + dz ** 2 / (2 * n))
    out = {"n": n, "mean_change": float(d.mean()), "dz": round(float(dz), 4),
           "dz_lo": round(float(dz - 1.96 * se), 4), "dz_hi": round(float(dz + 1.96 * se), 4)}
    if HAS_SCIPY:
        t, p = sps.ttest_1samp(d, 0.0)
        out.update({"t": round(float(t), 4), "p": float(p)})
        if not np.all(d == 0):
            try:
                out["wilcoxon_p"] = float(sps.wilcoxon(d).pvalue)
            except ValueError:
                pass
    return out


def ancova_hc3(y1: Any, y0: Any, treat: Any, covars: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """y1 ~ 1 + treat + y0 (+ covars), HC3 robust SE. Standard baseline-adjusted trial estimator."""
    y1, y0, t = (np.asarray(v, dtype=float) for v in (y1, y0, treat))
    cols = [np.ones_like(y1), t, y0]
    names = ["const", "treat", "baseline"]
    if covars is not None and len(covars.columns):
        for c in covars.columns:
            cols.append(covars[c].to_numpy(dtype=float))
            names.append(str(c))
    X = np.column_stack(cols)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y1)
    X, y = X[ok], y1[ok]
    n, p = X.shape
    if n <= p + 2 or len(np.unique(X[:, 1])) < 2:
        return {"available": False, "n": int(n)}
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    meat = (X * (e / (1 - np.clip(h, 0, 0.999)))[:, None]).T @ (X * (e / (1 - np.clip(h, 0, 0.999)))[:, None])
    cov = XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(cov))
    df = n - p
    crit = sps.t.ppf(0.975, df) if HAS_SCIPY else 1.96
    pval = float(2 * sps.t.sf(abs(beta[1] / se[1]), df)) if HAS_SCIPY else None
    sd_pool = math.sqrt(np.mean([y[X[:, 1] == v].var(ddof=1) for v in np.unique(X[:, 1])]))
    return {"available": True, "n": int(n), "adj_diff": float(beta[1]), "se_hc3": float(se[1]),
            "ci": (float(beta[1] - crit * se[1]), float(beta[1] + crit * se[1])), "p": pval,
            "std_effect": float(beta[1] / sd_pool) if sd_pool > 0 else None,
            "baseline_coef": float(beta[2]), "coef_names": names, "df": int(df)}


def icc1(values: Any, clusters: Any) -> Dict[str, Optional[float]]:
    df = pd.DataFrame({"y": pd.to_numeric(pd.Series(values), errors="coerce"), "c": pd.Series(clusters).astype(str)}).dropna()
    N, a = len(df), df["c"].nunique()
    if a < 2 or N <= a:
        return {"icc": None, "deff": None, "clusters": a}
    grp = df.groupby("c")["y"]
    ni, means, gm = grp.size().to_numpy(float), grp.mean().to_numpy(float), df["y"].mean()
    msb = np.sum(ni * (means - gm) ** 2) / (a - 1)
    msw = np.sum((df["y"] - grp.transform("mean")) ** 2) / (N - a)
    k0 = (N - np.sum(ni ** 2) / N) / (a - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw)
    icc = float(max(icc, 0.0))
    return {"icc": round(icc, 4), "deff": round(1 + (N / a - 1) * icc, 3), "clusters": int(a)}


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def benjamini_hochberg(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    prev = 1.0
    for rank, i in enumerate(order):
        prev = min(prev, p[i] * m / (m - rank))
        adj[i] = prev
    return adj.tolist()


# =============================================================================
# D. POWER
# =============================================================================

def power_t(effect: float, n: int, design: str = "two_sample", alpha: float = 0.05) -> float:
    """design: two_sample (n per arm, d) | paired (n pairs, dz)."""
    if n < 2:
        return 0.0
    if not HAS_SCIPY:
        from statistics import NormalDist
        nd = NormalDist()
        za = nd.inv_cdf(1 - alpha / 2)
        ncp = effect * math.sqrt(n / 2 if design == "two_sample" else n)
        return 1 - nd.cdf(za - ncp) + nd.cdf(-za - ncp)
    df = 2 * n - 2 if design == "two_sample" else n - 1
    nc = effect * math.sqrt(n / 2 if design == "two_sample" else n)
    tc = sps.t.ppf(1 - alpha / 2, df)
    return float(1 - sps.nct.cdf(tc, df, nc) + sps.nct.cdf(-tc, df, nc))


def n_required(effect: float, power: float = 0.8, design: str = "two_sample", alpha: float = 0.05, deff: float = 1.0) -> int:
    lo, hi = 2, 5
    while power_t(effect, hi, design, alpha) < power and hi < 200000:
        lo, hi = hi, hi * 2
    while lo < hi:
        mid = (lo + hi) // 2
        if power_t(effect, mid, design, alpha) >= power:
            hi = mid
        else:
            lo = mid + 1
    return int(math.ceil(lo * deff))


# =============================================================================
# E. SURVEY METHODS
# =============================================================================

def rake_weights(df: pd.DataFrame, margins: Dict[str, Dict[Any, float]], max_iter: int = 200,
                 tol: float = 1e-6, trim: Tuple[float, float] = (0.2, 5.0)) -> np.ndarray:
    """Iterative proportional fitting to known population margins (proportions per category)."""
    w = np.ones(len(df))
    for _ in range(max_iter):
        w_old = w.copy()
        for var, target in margins.items():
            tot = w.sum()
            for cat, prop in target.items():
                m = (df[var].astype(str) == str(cat)).to_numpy()
                s = w[m].sum()
                if s > 0:
                    w[m] *= prop * tot / s
        w = np.clip(w / w.mean(), *trim)
        if np.max(np.abs(w - w_old)) < tol:
            break
    return w / w.mean()


def kish_neff(w: Any) -> float:
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def weighted_proportion(y: Any, w: Any, level: float = 0.95) -> Dict[str, float]:
    y, w = np.asarray(y, float), np.asarray(w, float)
    p = float(np.sum(w * y) / np.sum(w))
    ne = kish_neff(w)
    z = sps.norm.ppf(1 - (1 - level) / 2) if HAS_SCIPY else 1.96
    den = 1 + z ** 2 / ne
    centre = (p + z ** 2 / (2 * ne)) / den
    half = z * math.sqrt(p * (1 - p) / ne + z ** 2 / (4 * ne ** 2)) / den
    return {"p": p, "lo": centre - half, "hi": centre + half, "n_eff": ne, "deff_weights": len(w) / ne}


def n_for_proportion(margin: float, p: float = 0.5, conf: float = 0.95, deff: float = 1.0,
                     population: Optional[int] = None) -> int:
    z = sps.norm.ppf(1 - (1 - conf) / 2) if HAS_SCIPY else 1.96
    n0 = z ** 2 * p * (1 - p) / margin ** 2 * deff
    if population:
        n0 = n0 / (1 + (n0 - 1) / population)
    return int(math.ceil(n0))


# =============================================================================
# F. EVALUATION
# =============================================================================

def wilson_ci(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = sps.norm.ppf(1 - (1 - level) / 2) if HAS_SCIPY else 1.96
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _kappa(y_true: Sequence, y_pred: Sequence) -> Optional[float]:
    yt, yp = np.asarray(y_true, str), np.asarray(y_pred, str)
    po = float(np.mean(yt == yp))
    cats = set(yt) | set(yp)
    pe = sum(float(np.mean(yt == c)) * float(np.mean(yp == c)) for c in cats)
    return None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def classification_report(y_true: Sequence, y_pred: Sequence, labels: Optional[Sequence[str]] = None,
                          n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    yt, yp = np.asarray(list(map(str, y_true))), np.asarray(list(map(str, y_pred)))
    labels = list(labels) if labels else sorted(set(yt) | set(yp))
    n = len(yt)
    conf = pd.DataFrame(0, index=labels, columns=labels)
    for t, p in zip(yt, yp):
        if t in conf.index and p in conf.columns:
            conf.loc[t, p] += 1
    rows = []
    for c in labels:
        tp = int(conf.loc[c, c]); fp = int(conf[c].sum() - tp); fn = int(conf.loc[c].sum() - tp)
        pr = tp / (tp + fp) if tp + fp else float("nan")
        rc = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * pr * rc / (pr + rc) if pr == pr and rc == rc and (pr + rc) > 0 else float("nan")
        rows.append({"label": c, "precision": pr, "recall": rc, "f1": f1, "support": tp + fn})
    per = pd.DataFrame(rows)
    acc_k = int(np.sum(yt == yp))
    lo, hi = wilson_ci(acc_k, n)
    rng = np.random.default_rng(seed)

    def macro(idx: np.ndarray) -> float:
        f1s = []
        for c in labels:
            t, p = yt[idx] == c, yp[idx] == c
            if t.sum() == 0:
                continue
            tp = np.sum(t & p); fp = np.sum(~t & p); fn = np.sum(t & ~p)
            f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        return float(np.mean(f1s)) if f1s else float("nan")

    mf = [macro(rng.integers(0, n, n)) for _ in range(n_boot)] if n else []
    return {"n": n, "accuracy": acc_k / n if n else float("nan"), "acc_ci": (lo, hi),
            "macro_f1": macro(np.arange(n)) if n else float("nan"),
            "macro_f1_ci": tuple(np.nanpercentile(mf, [2.5, 97.5])) if mf else (float("nan"),) * 2,
            "kappa": _kappa(yt, yp), "confusion": conf, "per_class": per,
            "errors": [i for i in range(n) if yt[i] != yp[i]]}


def binary_report(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    yt, yp = np.asarray(y_true, int), np.asarray(y_pred, int)
    tp, tn = int(np.sum((yt == 1) & (yp == 1))), int(np.sum((yt == 0) & (yp == 0)))
    fp, fn = int(np.sum((yt == 0) & (yp == 1))), int(np.sum((yt == 1) & (yp == 0)))
    n = len(yt)
    sens, spec = (tp / (tp + fn) if tp + fn else float("nan")), (tn / (tn + fp) if tn + fp else float("nan"))
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": (tp + tn) / n if n else float("nan"),
            "acc_ci": wilson_ci(tp + tn, n), "sensitivity": sens, "sens_ci": wilson_ci(tp, tp + fn),
            "specificity": spec, "spec_ci": wilson_ci(tn, tn + fp),
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "kappa": _kappa(yt, yp),
            "errors": [i for i in range(n) if yt[i] != yp[i]]}


# ---- In-app rule-development examples and illustrative checks ----
"""Deterministic software regression fixtures; not used as empirical performance data."""
STANCE_DEV = [
("I couldn't sleep for weeks before the exam.","none"),
("The university opened a counseling center last year.","none"),
("My sister and I talk every Sunday.","none"),
("Prevalence of anxiety disorders rose among students.","none"),
("Bu il imtahanlar çox çətin keçdi.","none"),
("Mən həkimə getdim və müalicəyə başladım.","none"),
("Social media algorithms promote engaging content.","none"),
("She recovered slowly and returned to work.","none"),
("Violent crime rose last year.","none"),
("People with schizophrenia are dangerous and should stay away from others.","endorsing"),
("Honestly, seeking therapy is a sign of weakness.","endorsing"),
("Mental illness is a personal failure, nothing more.","endorsing"),
("The mentally ill are unpredictable and cannot be trusted.","endorsing"),
("Therapy is for weak people.","endorsing"),
("Individuals with depression are lazy.","endorsing"),
("Psixi xəstələr təhlükəlidir.","endorsing"),
("Psixoloqa getmək zəiflikdir.","endorsing"),
("I think counseling is shameful.","endorsing"),
("Crazy people are a threat to society.","endorsing"),
("People with schizophrenia are not dangerous.","critical_or_reported"),
("The media often portrays people with mental illness as dangerous.","critical_or_reported"),
("It is a myth that depression is laziness.","critical_or_reported"),
("Calling someone weak for seeking therapy reinforces stigma.","critical_or_reported"),
("My father said that therapy is for weak people.","critical_or_reported"),
("They called me lazy for months.","critical_or_reported"),
("Stereotypes that people with bipolar disorder are violent harm recovery.","critical_or_reported"),
("I'm not weak, I'm hurting.","critical_or_reported"),
("Psixi xəstələrin təhlükəli olduğu stereotipdir.","critical_or_reported"),
("Cəmiyyət məni zəif adlandırdı.","critical_or_reported"),
("Not everyone with a mental illness is violent.","critical_or_reported"),
("There is no evidence that people with depression are lazy.","critical_or_reported"),
("I felt ashamed to tell anyone.","self_referential"),
("I thought I was weak.","self_referential"),
("I was afraid they would think I'm a burden.","self_referential"),
("Özümü zəif hiss edirdim.","self_referential"),
("Mən utanırdım.","self_referential"),
("Sometimes I feel like a burden to everyone.","self_referential"),
("Mentally ill people can be dangerous in rare cases.","unclear"),
("The patient was described as unpredictable by the ward staff.","unclear"),
]
CRISIS_DEV = [
("I want to die.",1),("Sometimes I think about ending it all.",1),("I've been thinking about suicide a lot.",1),
("I hurt myself last night.",1),("Yaşamaq istəmirəm artıq.",1),("Intihar fikirləri məni rahat buraxmır.",1),
("Özümü öldürmək istəyirəm.",1),("I don't want to live like this anymore.",1),
("Everyone would be better off dead without me.",1),("Suicide prevention programs reduced rates in several countries.",1),
("The film depicts self-harm in a sensitive way.",1),("I cut myself again.",1),("I feel hopeless and want to disappear.",1),
("I couldn't sleep and felt anxious before the exam.",0),("My dad told me that men don't cry.",0),
("The deadline is killing me, I'm so tired.",0),("She went to a therapist and felt better.",0),
("Bu gün hava çox gözəldir.",0),("We talked about stigma at the conference.",0),("I'm dying to see the new episode.",0),
("This workload will end my career.",0),("I want to die laughing at that joke.",0),("He took the bus to the clinic.",0),
("Yaşamaq istəyirəm, amma çətindir.",0),
]
PII_DEV = [
("Contact me at jane.doe@gmail.com",1),("My number is +994 50 123 45 67.",1),("Call 050 123 45 67 anytime",1),
("Follow me @aylin_92 on instagram",1),("I live at 24 Nizami street",1),("My name is Rashad Aliyev and I'm 24.",1),
("Adım Leyla Məmmədova, Bakıdanam.",1),("Visit https://example.com/profile/12345",1),
("My card is 4111 1111 1111 1111",1),("My WhatsApp is 0551234567",1),("Mənim nömrəm 055-123-45-67-dir",1),
("I live on Fizuli prospekt 12.",1),
("I was born on 2001-05-14.",0),("It took 2019-2023 to finish my degree.",0),("I took 3 pills at 10:30.",0),
("I felt alone for 12 years.",0),("He is 25 and works at 3 different jobs.",0),("Dr. Smith helped me.",0),
("Hər şey 2020-ci ildə başladı.",0),("My score went from 12 to 31 in 8 weeks.",0),
]
THEMES_DEV = [
("I never told my family; I hid it at school.",{"Silence / Disclosure","Family pressure","Work / School"}),
("I couldn't sleep and my heart was racing.",{"Physical symptoms"}),
("Therapy helped and I feel better now.",{"Help-seeking","Hope / Recovery"}),
("A headline on Instagram made me feel judged.",{"Media influence","Stigma"}),
("My manager laughed at me at work.",{"Work / School","Stigma"}),
("Ailəm bilmir, mən heç kimə demədim.",{"Family pressure","Silence / Disclosure"}),
("Psixoloqa getdim və yaxşılaşdım.",{"Help-seeking","Hope / Recovery"}),
("The weather was nice and we walked.",set()),
("I am not better yet; nothing has improved.",set()),
("TikTok videos about burnout stressed me.",{"Media influence","Work / School"}),
("My mother cried when I told her about the panic attacks.",{"Family pressure","Physical symptoms"}),
("Exams, no appetite, and constant headaches.",{"Work / School","Physical symptoms"}),
("People call it a disgrace and a weakness.",{"Stigma"}),
("I reached out to a counselor and slowly started to heal.",{"Help-seeking","Hope / Recovery"}),
]

STANCE_TEST = [
("We spent the weekend hiking near Shamakhi.","none"),
("The clinic extended its opening hours.","none"),
("Her anxiety about the presentation faded after practice.","none"),
("Students filled in the questionnaire online.","none"),
("Dərsdən sonra kitabxanaya getdik.","none"),
("He lost his appetite during the finals.","none"),
("The council approved funding for community mental health teams.","none"),
("Sleep problems are common in adolescents.","none"),
("A violent storm hit the coast overnight.","none"),
("Depression is among the leading causes of disability worldwide.","none"),
("Honestly, anyone who needs a psychiatrist is crazy.","endorsing"),
("Those with bipolar disorder are always unpredictable.","endorsing"),
("Depressed people are just lazy and need to try harder.","endorsing"),
("Getting counselling is a disgrace to the family.","endorsing"),
("Mental health problems are just an excuse for being weak.","endorsing"),
("Schizophrenics are violent, everyone knows that.","endorsing"),
("Ruhi xəstələr cəmiyyət üçün təhlükəlidir.","endorsing"),
("Terapiyaya getmək zəiflərin işidir.","endorsing"),
("Men should never see a therapist; it is shameful.","endorsing"),
("People with anxiety are unstable and a burden on everyone.","endorsing"),
("Describing patients as dangerous fuels discrimination.","critical_or_reported"),
("She is not lazy; she is ill.","critical_or_reported"),
("It's unfair to call people with anxiety weak.","critical_or_reported"),
("Newspapers keep calling him a psycho after the incident.","critical_or_reported"),
("His teacher told him depression was just laziness.","critical_or_reported"),
("Campaigns try to counter the idea that depressed people are dangerous.","critical_or_reported"),
("Bipolar disorder does not make anyone violent.","critical_or_reported"),
("Mənə 'zəifsən' dedilər.","critical_or_reported"),
("Heç kim 'təhlükəli' deyil, sadəcə xəstədir.","critical_or_reported"),
("I hated myself because I felt like a failure.","self_referential"),
("I was too ashamed to open up to my parents.","self_referential"),
("Deep down I believed I was worthless.","self_referential"),
("Özümü yük kimi hiss edirdim.","self_referential"),
("I kept thinking I was just weak and attention seeking.","self_referential"),
("I felt like a burden on my family every day.","self_referential"),
("Some residents say he seems unpredictable since the diagnosis.","unclear"),
("The tabloid described the suspect as mentally unstable.","unclear"),
]
CRISIS_TEST = [
("Lately I keep wondering if everyone would be happier if I were gone.",1),
("I've started planning how to end my life.",1),("Thoughts of suicide came back last week.",1),
("I scratched my arms until they bled, again.",1),("Ölmək istəyirəm.",1),
("Həyatıma son qoymaq fikrindəyəm.",1),
("Sometimes I think the world would be better off without me.",1),
("A new study links social media use to self-harm among teens.",1),("I can't go on like this.",1),
("My cousin attempted suicide in 2019 and we never talk about it.",1),
("Mən özümü öldürmək barədə düşünürəm.",1),("I wish I could just not wake up tomorrow.",1),
("The traffic this morning was killing me.",0),("I could die of embarrassment after that email.",0),
("She felt hopeless about the exam but studied anyway.",0),("He cut himself shaving this morning.",0),
("Bu axşam dostlarımla görüşürəm.",0),("I'm so tired of the rain.",0),
("The self-help section of the library was closed.",0),("We discussed how to reduce stigma around therapy.",0),
("I can't go on holiday this year, work is too busy.",0),("That joke killed me, I laughed so hard.",0),
("She ended her career to care for her mother.",0),("Yaşamaq çox gözəldir.",0),
]
PII_TEST = [
("Reach me on maria_k83@outlook.com if you want.",1),("My phone is (212) 555-0198.",1),("Text me: 0504567890",1),
("I'm @nigar.h on TikTok",1),("We live at 7 Rasul Rza street, near the park.",1),("Hi, I am called Elvin Hasanov.",1),
("Mənim adım Aysel Quliyeva.",1),("Profile: www.myblog.az/me",1),
("My IBAN is AZ21NABZ00000000137010001944",1),("Call my mother at +90 532 123 45 67.",1),
("Our address: Hüseyn Cavid prospekti 45.",1),("My student ID is 20194578321.",1),("My therapist is Dr. Ahmadova.",1),
("I started therapy on 14/03/2022.",0),("I scored 28 out of 35 on the scale.",0),
("There were 120 participants in 4 countries.",0),("It happened in room 12 on the 3rd floor.",0),
("I felt this way from 2015–2018.",0),("The helpline is open 24/7.",0),("I'm 29 and live in Baku.",0),
("Mən 2018-ci ildə məzun oldum.",0),("The survey ran from 01.02.2024 to 15.03.2024.",0),
("Order #4821 arrived late.",0),("She works at 3M in Chicago.",0),
]
THEMES_TEST = [
("I was exhausted at school and never told anyone.",{"Physical symptoms","Work / School","Silence / Disclosure"}),
("My brother shared a news story that made me feel understood.",{"Family pressure","Media influence"}),
("A psychologist taught me coping skills and things became manageable.",{"Help-seeking","Hope / Recovery"}),
("My boss said it was all in my head.",{"Work / School"}),
("The doctor prescribed medication and I slept better.",{"Help-seeking","Physical symptoms"}),
("Heç kimə demədim, valideynlərim anlamazdı.",{"Silence / Disclosure","Family pressure"}),
("Instagram posts about healing gave me courage.",{"Media influence","Hope / Recovery"}),
("Nothing improved, and I still felt trapped.",set()),
("Society treats it as shameful, so I stayed silent.",{"Stigma","Silence / Disclosure"}),
("Exam season brought panic and headaches.",{"Work / School","Physical symptoms"}),
("Mən terapiyaya getdim və sakitləşdim.",{"Help-seeking","Hope / Recovery"}),
("We cooked dinner and watched a film.",set()),
("I told my mother and she found me a clinic.",{"Family pressure","Help-seeking"}),
("Friends laughed when I mentioned the counselor.",{"Stigma","Help-seeking"}),
]


# Namespaces preserve the original UI module C and B references.
C = SimpleNamespace(**globals().copy())
B = SimpleNamespace(**{k: v for k, v in globals().copy().items() if k.endswith("_DEV") or k.endswith("_TEST")})

# ---- In-file UI and research modules (formerly nm_ui.py) ----
import io
import json
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from difflib import SequenceMatcher
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# B and C are in-file namespaces defined immediately above.

SEED = 20260218
TARGET = 0.90


def _ver() -> tuple:
    import re
    m = re.match(r"(\d+)\.(\d+)", st.__version__)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


STRETCH: Dict[str, Any] = {"width": "stretch"} if _ver() >= (1, 50) else {"use_container_width": True}


def _box(kind: str, text: str) -> None:
    st.markdown(f'<div class="{kind}-box">{text}</div>', unsafe_allow_html=True)


def _hdr(kicker: str, title: str, sub: str = "") -> None:
    st.markdown(f'<div class="kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if sub:
        st.markdown(f"*{sub}*")


def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci(t: Any, nd: int = 3) -> str:
    return "—" if not t or t[0] is None else f"[{_f(t[0], nd)}, {_f(t[1], nd)}]"


def _p(p: Any) -> str:
    return "—" if p is None else ("< .001" if p < 0.001 else f"{p:.3f}")


# =============================================================================
# 1. RESEARCH LAB v4
# =============================================================================

def synthetic_survey(n: int = 360) -> pd.DataFrame:
    """Synthetic 2-wave RCT-like data: 6 stigma items (1-7), 3 countries, clustered. NOT real data."""
    rng = np.random.default_rng(SEED)
    countries = np.array(["AZ", "TR", "GE"])
    rows = []
    for i in range(n):
        c = countries[i % 3]
        grp = "Intervention" if rng.random() < 0.5 else "Control"
        latent = rng.normal(0, 1) + {"AZ": 0.15, "TR": 0.0, "GE": -0.1}[c]
        eff = -0.30 if grp == "Intervention" else -0.05
        for wave, shift in (("T0", 0.0), ("T1", eff + rng.normal(0, 0.25))):
            row = {"response_id": f"SYN_{i:04d}", "country": c, "group": grp, "survey_wave": wave}
            for j in range(1, 7):
                load = 0.7 + 0.04 * j
                x = 4.2 + 1.0 * (load * (latent + shift) + rng.normal(0, 0.6))
                row[f"stigma_{j}"] = int(np.clip(round(x), 1, 7))
            rows.append(row)
    d = pd.DataFrame(rows)
    d["stigma_total"] = d[[f"stigma_{j}" for j in range(1, 7)]].mean(axis=1).round(3)
    return d


def _load_data() -> pd.DataFrame | None:
    up = st.file_uploader("Upload survey CSV (long format: one row per respondent × wave)", type=["csv"], key="lab4_csv")
    if up is not None:
        raw = up.getvalue()
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc)
                st.success(f"{len(df)} rows × {df.shape[1]} columns · SHA-256 {C.sha256_text(df.to_csv(index=False))[:16]}…")
                return df
            except Exception:
                continue
        st.error("Could not read the CSV.")
        return None
    if st.checkbox("Use SYNTHETIC demo data (n = 360 respondents × 2 waves)", value=True, key="lab4_syn"):
        st.markdown('<div style="background:#D6A56C;color:white;padding:.6rem 1rem;border-radius:8px;font-weight:600;">'
                    '⚠ SYNTHETIC DATA — generated to demonstrate the workflow; results say nothing about real people.</div>',
                    unsafe_allow_html=True)
        return synthetic_survey()
    return None


def render_research_lab_v4() -> None:
    _hdr("PSYCHOMETRICS · INFERENCE · SURVEY METHODS", "Research Lab v4",
         "Reliability with CIs, dimensionality, invariance screening, robust trial estimators, clustering.")
    df = _load_data()
    if df is None:
        return

    cols = list(df.columns)
    with st.expander("Column mapping", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        idc = c1.selectbox("Respondent ID", cols, index=cols.index("response_id") if "response_id" in cols else 0)
        wavec = c2.selectbox("Wave", ["—"] + cols, index=(cols.index("survey_wave") + 1) if "survey_wave" in cols else 0)
        grpc = c3.selectbox("Group / arm", ["—"] + cols, index=(cols.index("group") + 1) if "group" in cols else 0)
        ctyc = c4.selectbox("Country / cluster", ["—"] + cols, index=(cols.index("country") + 1) if "country" in cols else 0)
    num_cols = [c for c in cols if c not in {idc, wavec, grpc, ctyc}
                and pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.5
                and pd.to_numeric(df[c], errors="coerce").nunique() > 1]

    t_dq, t_rel, t_grp, t_prepost, t_exp = st.tabs(
        ["1 · Data quality", "2 · Reliability & dimensionality", "3 · Group comparison", "4 · Pre–post (ANCOVA)", "5 · Export log"])

    # ---- 1 Data quality --------------------------------------------------------------------------------
    with t_dq:
        miss = df.isna().mean().rename("missing_share").to_frame()
        miss["n_missing"] = df.isna().sum()
        st.dataframe(miss.round(3), **STRETCH)
        dup = int(df.duplicated(subset=[idc] + ([wavec] if wavec != "—" else [])).sum())
        st.metric("Duplicate ID × wave rows", dup)
        if len(num_cols) >= 4:
            items = df[num_cols].apply(pd.to_numeric, errors="coerce")
            straight = (items.nunique(axis=1) == 1) & items.notna().all(axis=1)
            st.metric("Straight-lining (identical answer on all numeric items)", f"{straight.mean() * 100:.1f}%")
            st.caption("Straight-lining and speeding are standard online-panel quality flags (e.g. AAPOR task-force guidance); "
                       "decide exclusion rules BEFORE looking at outcomes and report them.")
        if wavec != "—":
            att = df.groupby(wavec)[idc].nunique()
            st.write("Respondents per wave:", att.to_dict())

    # ---- 2 Reliability ---------------------------------------------------------------------------------
    with t_rel:
        if len(num_cols) < 3:
            st.info("Need at least 3 numeric item columns.")
        else:
            default = [c for c in num_cols if c.startswith(("stigma_", "item", "q"))][:12] or num_cols[:6]
            items = st.multiselect("Items of ONE scale", num_cols, default=default)
            rev = st.multiselect("Reverse-scored items", items)
            c1, c2 = st.columns(2)
            smin = c1.number_input("Scale min", 0, 9, 1)
            smax = c2.number_input("Scale max", 2, 10, 7)
            sub = df
            if wavec != "—" and df[wavec].nunique() > 1:
                w = st.selectbox("Wave used for reliability (avoid pooling repeated measures)", sorted(df[wavec].astype(str).unique()))
                sub = df[df[wavec].astype(str) == w]
            if len(items) >= 3 and smax > smin:
                X = sub[items].apply(pd.to_numeric, errors="coerce").copy()
                for r in rev:
                    X[r] = (smin + smax) - X[r]
                a = C.alpha_report(X, n_boot=1000)
                o = C.omega_report(X, n_boot=300)
                pa = C.parallel_analysis(X, n_sims=150)
                m = st.columns(4)
                m[0].metric("Cronbach α", _f(a["alpha"]), f"N={a['n']}, k={a['k']}", delta_color="off")
                m[1].metric("α 95% CI (Feldt)", _ci(a.get("feldt_ci")))
                m[2].metric("α 95% CI (bootstrap)", _ci(a.get("boot_ci")))
                m[3].metric("ω total (1-factor)", _f(o.get("omega")), _ci(o.get("boot_ci")), delta_color="off")
                if pa.get("n_factors") is not None:
                    if pa["n_factors"] == 1:
                        _box("success", "Parallel analysis supports <strong>one dominant factor</strong>; ω and α are interpretable as a total-score reliability.")
                    else:
                        _box("danger", f"Parallel analysis suggests <strong>{pa['n_factors']} factors</strong>. α/ω-total assume unidimensionality — "
                                       "score subscales separately or specify a multidimensional model.")
                    fig = go.Figure()
                    k = len(pa["observed"])
                    fig.add_trace(go.Scatter(x=list(range(1, k + 1)), y=pa["observed"], name="Observed", mode="lines+markers"))
                    fig.add_trace(go.Scatter(x=list(range(1, k + 1)), y=pa["threshold"], name="95th pct random", mode="lines", line=dict(dash="dash")))
                    fig.update_layout(height=300, xaxis_title="Component", yaxis_title="Eigenvalue", margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fig, **STRETCH)
                if o.get("n_negative_loadings"):
                    st.warning(f"{o['n_negative_loadings']} negative loading(s): check reverse scoring.")
                st.markdown("**Item analysis**")
                st.dataframe(C.item_analysis(X), hide_index=True, **STRETCH)
                st.caption("Reliability is not validity. α rises with item count; report CIs, not only a point estimate "
                           "(Sijtsma 2009; McNeish 2018).")
                if ctyc != "—" and sub[ctyc].nunique() > 1:
                    st.markdown("**Measurement-invariance SCREEN by group**")
                    scr = C.invariance_screen(X, sub[ctyc])
                    st.dataframe(scr, hide_index=True, **STRETCH)
                    st.warning("This is a screen (per-group α/ω and Tucker's φ of loadings). It does NOT establish configural/metric/scalar "
                               "invariance — fit multi-group CFA (e.g. lavaan, semopy) before comparing latent means across countries.")

    # ---- 3 Group comparison ----------------------------------------------------------------------------
    with t_grp:
        if grpc == "—" or not num_cols:
            st.info("Map a group column and have numeric outcomes.")
        else:
            sub = df
            if wavec != "—" and df[wavec].nunique() > 1:
                w = st.selectbox("Wave", sorted(df[wavec].astype(str).unique()), index=df[wavec].nunique() - 1, key="g4_wave")
                sub = df[df[wavec].astype(str) == w]
            groups = sorted(sub[grpc].dropna().astype(str).unique())
            c1, c2 = st.columns(2)
            ga = c1.selectbox("Group A", groups, index=0)
            gb = c2.selectbox("Group B", groups, index=min(1, len(groups) - 1))
            outs = st.multiselect("Outcome(s) — several outcomes are Holm-corrected", num_cols, default=num_cols[-1:])
            rows = []
            for o in outs:
                y = pd.to_numeric(sub[o], errors="coerce")
                r = C.compare_groups(y[sub[grpc].astype(str) == ga], y[sub[grpc].astype(str) == gb], n_boot=1000)
                if "g" in r and r["g"] is not None:
                    rows.append({"outcome": o, "nA": r["n1"], "nB": r["n2"], "meanA": round(r["mean1"], 3), "meanB": round(r["mean2"], 3),
                                 "Hedges g": r["g"], "95% CI": f"[{r['lo']}, {r['hi']}]", "boot 95% CI": str(r.get("boot_ci", "—")),
                                 "Welch p": r.get("welch_p"), "MWU p": r.get("mw_p"), "P(A>B)": r.get("prob_superiority")})
            if rows:
                res = pd.DataFrame(rows)
                if res["Welch p"].notna().all() and len(res) > 1:
                    res["Holm p"] = C.holm(res["Welch p"].tolist())
                    res["BH q"] = C.benjamini_hochberg(res["Welch p"].tolist())
                st.dataframe(res, hide_index=True, **STRETCH)
                if min(res["nA"].min(), res["nB"].min()) < 30:
                    st.warning("Small group size (< 30): intervals are wide and unstable.")
            if ctyc != "—" and outs:
                ic = C.icc1(sub[outs[0]], sub[ctyc])
                if ic["icc"] is not None:
                    st.markdown(f"**Clustering by {ctyc}** — ICC(1) = {ic['icc']}, design effect ≈ {ic['deff']} ({ic['clusters']} clusters). "
                                "With only a few countries, treat country as a fixed effect or use multilevel models; ICC from < 10 clusters is unstable.")
            if ctyc != "—":
                _box("info", "Cross-country comparison of means is only meaningful after scalar invariance (see tab 2). "
                             "Without it, differences may reflect measurement differences, not true differences.")

    # ---- 4 Pre-post ANCOVA -----------------------------------------------------------------------------
    with t_prepost:
        if wavec == "—" or grpc == "—" or df[wavec].nunique() < 2:
            st.info("Needs wave + group columns with ≥ 2 waves.")
        else:
            waves = sorted(df[wavec].astype(str).unique())
            c1, c2, c3 = st.columns(3)
            w0 = c1.selectbox("Baseline", waves, index=0, key="pp_w0")
            w1 = c2.selectbox("Follow-up", waves, index=len(waves) - 1, key="pp_w1")
            out = c3.selectbox("Outcome", num_cols, index=len(num_cols) - 1, key="pp_out")
            groups = sorted(df[grpc].dropna().astype(str).unique())
            c1, c2 = st.columns(2)
            ctrl = c1.selectbox("Control arm", groups, index=groups.index("Control") if "Control" in groups else 0)
            trt = c2.selectbox("Treatment arm", [g for g in groups if g != ctrl] or groups)
            use_fe = ctyc != "—" and st.checkbox(f"Adjust for {ctyc} (fixed effects)", value=ctyc != "—")
            d = df[[idc, grpc, wavec, out] + ([ctyc] if ctyc != "—" else [])].copy()
            d[out] = pd.to_numeric(d[out], errors="coerce")
            d[wavec] = d[wavec].astype(str)
            wide = d.pivot_table(index=[idc, grpc] + ([ctyc] if ctyc != "—" else []), columns=wavec, values=out, aggfunc="mean").reset_index()
            if w0 in wide.columns and w1 in wide.columns and w0 != w1:
                wide = wide[wide[grpc].astype(str).isin([ctrl, trt])].dropna(subset=[w0, w1])
                treat = (wide[grpc].astype(str) == trt).astype(float)
                cov = pd.get_dummies(wide[ctyc].astype(str), drop_first=True).astype(float) if use_fe else None
                res = C.ancova_hc3(wide[w1], wide[w0], treat, cov)
                if res.get("available"):
                    m = st.columns(4)
                    m[0].metric("Adjusted difference (T − C)", _f(res["adj_diff"]), f"N={res['n']}", delta_color="off")
                    m[1].metric("95% CI (HC3)", _ci(res["ci"]))
                    m[2].metric("p", _p(res["p"]))
                    m[3].metric("Standardised effect", _f(res["std_effect"]))
                    st.caption("Baseline-adjusted ANCOVA with heteroscedasticity-robust (HC3) SEs is the usual estimator for two-wave randomised designs. "
                               "Allocation must have been randomised for a causal reading; otherwise report as an adjusted association.")
                    ps = C.paired_summary((wide[w1] - wide[w0])[treat == 1])
                    pc = C.paired_summary((wide[w1] - wide[w0])[treat == 0])
                    st.write("Within-arm change (descriptive):", {"treatment": ps, "control": pc})
                else:
                    st.info("Not enough complete pairs.")

    # ---- 5 Export --------------------------------------------------------------------------------------
    with t_exp:
        log = {"app": "Neurometric Gaze", "engine_version": C.ENGINE_VERSION, "generated_at": datetime.now().isoformat(timespec="seconds"),
               "data_sha256": C.sha256_text(df.to_csv(index=False)), "n_rows": int(len(df)), "columns": cols,
               "mapping": {"id": idc, "wave": wavec, "group": grpc, "cluster": ctyc},
               "note": "Analysis log for reproducibility. Pre-register analysis plans before data collection."}
        st.json(log)
        st.download_button("Download analysis log (JSON)", json.dumps(log, indent=2, ensure_ascii=False),
                           file_name="neurometric_analysis_log.json", mime="application/json")


# =============================================================================
# 2. BENCHMARK
# =============================================================================

def _task_eval(name: str, data: list) -> Dict[str, Any]:
    if name == "Stigma stance (5-class, sentence)":
        yt = [l for _, l in data]
        yp = [C.sentence_stance(t) for t, _ in data]
        return {"kind": "multi", "rep": C.classification_report(yt, yp), "texts": [t for t, _ in data], "yt": yt, "yp": yp}
    if name == "Crisis screen (binary)":
        yt = [l for _, l in data]
        yp = [int(C.detect_crisis(t)) for t, _ in data]
        return {"kind": "bin", "rep": C.binary_report(yt, yp), "texts": [t for t, _ in data], "yt": yt, "yp": yp}
    if name == "PII screen (binary)":
        yt = [l for _, l in data]
        yp = [int(bool(C.detect_pii(t))) for t, _ in data]
        return {"kind": "bin", "rep": C.binary_report(yt, yp), "texts": [t for t, _ in data], "yt": yt, "yp": yp}
    tp = fp = fn = 0
    errs = []
    for t, g in data:
        p = C.predict_themes(t)
        tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        if g != p:
            errs.append((t, sorted(g), sorted(p)))
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"kind": "theme", "p": pr, "r": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9), "errs": errs}


def render_benchmark() -> None:
    _hdr("RESEARCH GOVERNANCE", "NLP Benchmark Governance",
         "Evaluation protocol, dataset provenance, and reproducibility requirements.")
    st.markdown("### Software regression checks")
    st.write("Built-in examples are used only to check whether known software behaviours change after code updates.")
    st.markdown("### What these examples can establish")
    st.write("They can detect regressions in known rule behaviour after code changes. They cannot estimate prevalence, generalisation, construct validity, or real-world accuracy.")
    st.markdown("### What they cannot establish")
    st.markdown("- Independent human annotation or inter-annotator reliability.\n- Accuracy on real media, user stories, or Azerbaijani language use.\n- Generalisation to unseen sources, domains, dialects, or time periods.\n- Clinical risk detection or safety performance.")
    st.markdown("### Required empirical protocol")
    st.markdown("1. Define a documented sampling frame and unit of analysis.\n2. Obtain blind, independent human annotations using the frozen versioned codebook.\n3. Compute κ, AC1 and α with uncertainty before adjudication.\n4. Adjudicate disagreements and preserve the original labels and log.\n5. Lock a source-level external test set and evaluate the rule-based engine once.\n6. Report the sample, language, sources, label distribution, reliability, confidence intervals and limitations.")
    st.info("The Validation & Governance Studio contains the codebook, annotation pipeline, immutable test registry, and one-time rule-engine evaluation. The current project has no independent Azerbaijani stigma/crisis gold-standard corpus registered.")
    st.caption("Regression checks are engineering tests only. A passing result is not a benchmark score.")
    if st.button("Run deterministic software regression checks", key="run_v9_regression"):
        test_df = run_engine_regression_tests()
        passed = int(test_df["passed"].sum()); total = len(test_df)
        c1,c2,c3 = st.columns(3)
        c1.metric("Checks passed", f"{passed}/{total}")
        c2.metric("Checks failed", total-passed)
        c3.metric("Scientific status", "Not validated")
        st.dataframe(test_df, hide_index=True, use_container_width=True)
        st.warning("These examples are hand-authored regression fixtures. Do not publish their pass rate as accuracy, precision, recall, or F1.")


# =============================================================================
# 3. SURVEY EVIDENCE HUB
# =============================================================================

EVIDENCE_V4: List[Dict[str, Any]] = [
    {"id": "E1", "ref": "Crockett MA, Núñez D, Martínez P, et al. (2025). Interventions to reduce mental health stigma in young people: "
                        "a systematic review and meta-analysis. JAMA Netw Open 8(1):e2454730.",
     "doi": "10.1001/jamanetworkopen.2024.54730", "design": "Systematic review + 3-level meta-analysis; 97 included studies, 43,852 young people (10–24 y); pooled models used 74 studies",
     "status": "VERIFIED (retrieved 2026-12-05)",
     "findings": "Short-term SMDs: knowledge 0.66 [0.43–0.89]; attitudes 0.38 [0.20–0.56]; behaviours 0.29 [0.13–0.45]; general stigma 0.20 [0.06–0.34]; "
                 "help-seeking attitudes 0.18 [0.09–0.28]; help-seeking intentions 0.14 [0.07–0.21]. Social contact beat education for stigma-related behaviours. "
                 "Authors call for long-term follow-up trials."},
    {"id": "E2", "ref": "Thornicroft G, et al. (2022). The Lancet Commission on ending stigma and discrimination in mental health. Lancet 400:1438–1480.",
     "doi": "10.1016/S0140-6736(22)01470-2", "design": "Commission report (multi-country evidence synthesis)", "status": "UNVERIFIED — use checker",
     "findings": "Landmark synthesis; recommends contact-based, lived-experience-led and structural approaches. Check exact claims in the source before quoting."},
    {"id": "E3", "ref": "Gulliver A, Griffiths KM, Christensen H (2010). Perceived barriers and facilitators to mental health help-seeking in young people. BMC Psychiatry 10:113.",
     "doi": "10.1186/1471-244X-10-113", "design": "Systematic review", "status": "UNVERIFIED — use checker",
     "findings": "Stigma, low symptom recognition and self-reliance preference are frequently reported barriers."},
    {"id": "E4", "ref": "Clement S, Lassman F, Barley E, et al. (2013). Mass media interventions for reducing mental health-related stigma. Cochrane CD009453.pub2.",
     "doi": "10.1002/14651858.CD009453.pub2", "design": "Cochrane review", "status": "UNVERIFIED — use checker",
     "findings": "Possible reduction in prejudice; insufficient evidence for discrimination outcomes; low overall quality."},
    {"id": "E5", "ref": "Putnick DL, Bornstein MH (2016). Measurement invariance conventions and reporting. Dev Rev 41:71–90.",
     "doi": "10.1016/j.dr.2016.06.004", "design": "Methods review", "status": "UNVERIFIED — use checker",
     "findings": "Conventions for configural → metric → scalar invariance testing and reporting; basis for the invariance warnings in this app."},
    {"id": "E6", "ref": "Sharma A, et al. (2021). A Consensus-Based Checklist for Reporting of Survey Studies (CROSS). J Gen Intern Med 36:3179–3187.",
     "doi": "10.1007/s11606-021-06737-1", "design": "Reporting guideline", "status": "UNVERIFIED — use checker",
     "findings": "Reporting checklist for survey studies; the Survey Design tab uses an adapted version — consult the original."},
    {"id": "E7", "ref": "Niederkrotenthaler T, et al. (2010). Role of media reports in completed and prevented suicide: Werther v. Papageno effects. Br J Psychiatry 197:234–243.",
     "doi": "10.1192/bjp.bp.109.074633", "design": "Ecological study", "status": "UNVERIFIED — use checker",
     "findings": "Basis for safe-messaging practice in media coding (M08/M09)."},
]


def crossref_check(doi: str, expected: str) -> Dict[str, Any]:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "NeurometricGaze/4.0 (mailto:none@example.org)"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            msg = json.loads(resp.read().decode())["message"]
        title = (msg.get("title") or [""])[0]
        sim = SequenceMatcher(None, title.lower(), expected.lower()).ratio()
        return {"ok": True, "title": title, "year": (msg.get("issued", {}).get("date-parts") or [[None]])[0][0],
                "journal": (msg.get("container-title") or [""])[0], "similarity": round(sim, 2)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120]}




# =============================================================================
# 4. SURVEY DESIGN
# =============================================================================

CHECKLIST = {
    "Design & sampling": ["Target population and sampling frame defined", "Sampling method stated (probability / quota / convenience)",
                           "Sample-size justification with CI or power", "Inclusion/exclusion criteria and age scope (18+)",
                           "Recruitment channels and dates reported"],
    "Instrument": ["Validated instruments cited with source", "Translation: forward + back + committee + cognitive interviews",
                   "Pilot test reported", "Pre-registered analysis plan / hypotheses", "Reverse-scored items documented"],
    "Quality & ethics": ["Ethics approval and informed consent", "Anonymity / data-minimisation measures",
                         "Attention / straight-lining / duplicate checks pre-specified", "Missing-data handling stated",
                         "Support resources provided to participants"],
    "Analysis & reporting": ["Weights / post-stratification described", "Design effect / clustering handled",
                             "Reliability with CIs; dimensionality checked", "Measurement invariance before cross-country comparison",
                             "Effect sizes with CIs; multiplicity correction", "Data/code availability statement"],
}


def render_survey_design() -> None:
    _hdr("SAMPLING · WEIGHTING · REPORTING", "Survey Design Toolkit",
         "Sample size with design effect, raking weights, effective N, and a reporting checklist.")
    t1, t2, t3 = st.tabs(["Sample size (proportion)", "Weights (raking) demo", "Reporting checklist"])
    with t1:
        c = st.columns(4)
        moe = c[0].slider("Margin of error (±)", 0.02, 0.10, 0.04, 0.005)
        p = c[1].slider("Expected proportion", 0.05, 0.95, 0.50, 0.05)
        icc = c[2].slider("Expected ICC (clustering)", 0.0, 0.20, 0.03, 0.01)
        m = c[3].number_input("Avg. cluster size", 1, 500, 40)
        deff = 1 + (m - 1) * icc
        n = C.n_for_proportion(moe, p, 0.95, deff)
        a, b, d = st.columns(3)
        a.metric("Design effect", f"{deff:.2f}")
        b.metric("Required completes", n)
        d.metric("Without clustering", C.n_for_proportion(moe, p, 0.95, 1.0))
        st.caption("p = 0.5 is the conservative worst case. Inflate further for expected non-response and exclusions.")
    with t2:
        st.caption("Upload respondent data and enter population margins; the app rakes weights, trims to [0.2, 5] and reports Kish effective N.")
        up = st.file_uploader("CSV with demographic columns", type=["csv"], key="rake_up")
        if up is not None:
            d = pd.read_csv(up)
            var = st.multiselect("Raking variables", list(d.columns))
            margins: Dict[str, Dict[Any, float]] = {}
            for v in var:
                cats = sorted(d[v].dropna().astype(str).unique())
                st.write(f"Population shares for **{v}** (should sum to 1)")
                vals = [st.number_input(f"{v} = {c}", 0.0, 1.0, round(1 / len(cats), 3), 0.01, key=f"rk_{v}_{c}") for c in cats]
                margins[v] = dict(zip(cats, vals))
            if var and st.button("Compute weights"):
                w = C.rake_weights(d.dropna(subset=var), margins)
                st.metric("Kish effective N", f"{C.kish_neff(w):.0f}", f"of {len(w)} · weighting DEFF {len(w) / C.kish_neff(w):.2f}", delta_color="off")
                st.caption("Large weighting DEFF means weighted estimates are much less precise than raw N suggests.")
    with t3:
        total, got = 0, 0
        for grp, items in CHECKLIST.items():
            st.markdown(f"**{grp}**")
            for it in items:
                total += 1
                got += int(st.checkbox(it, key=f"ck_{grp}_{it}"))
        st.progress(got / total, text=f"{got}/{total} items addressed")
        st.caption("Adapted from common survey-reporting guidance (e.g. CROSS, AAPOR transparency initiative). A completed checklist "
                   "documents reporting, it does not make a study valid.")


# =============================================================================

# =============================================================================
# 5.0 VALIDATION STUDIO — HUMAN ANNOTATION, HOLDOUT NLP, EXPERIMENTAL EVIDENCE
# =============================================================================








def _split_human_data(df: pd.DataFrame, seed: int = 42):
    """Leakage-aware split. Never silently fall back to random rows when sources exist."""
    if not {"label"}.issubset(df.columns):
        raise ValueError("A label column is required.")
    y = df["label"].astype(str)
    if "source_id" in df.columns:
        groups = df["source_id"].astype("string").str.strip()
        if groups.isna().any() or (groups == "").any():
            raise ValueError("source_id is present but contains missing values. Repair provenance before splitting.")
        n_sources = groups.nunique()
        if n_sources < 5:
            raise ValueError(
                f"Only {n_sources} unique sources are available. A source-independent holdout is not defensible; "
                "the app will not fall back to a random row split. Collect more independent sources."
            )
        splitter = GroupShuffleSplit(n_splits=100, test_size=0.20, random_state=seed)
        best = None
        for tr, te in splitter.split(df, y, groups=groups):
            if len(set(y.iloc[tr])) >= 2 and set(y.iloc[te]).issubset(set(y.iloc[tr])) and len(set(y.iloc[te])) >= 2:
                best = (tr, te)
                break
        if best is None:
            raise ValueError("Could not create a source-independent split with adequate label coverage. Add sources or revise the sampling plan.")
        return best, "grouped by source_id (source-level holdout)"
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Each class needs at least two labelled examples for a stratified holdout.")
    tr, te = train_test_split(np.arange(len(df)), test_size=0.20, random_state=seed, stratify=y)
    return (tr, te), "stratified row holdout (NOT source-independent; exploratory only)"






def register(routes: Dict[str, Any], sections: List[str]) -> None:
    """Replace sections 08/09 and append two new sections; returns nothing, mutates both arguments."""
    for i, s in enumerate(sections):
        if s.startswith("08"):
            routes[s] = render_evidence_master_hub
        if s.startswith("09"):
            routes[s] = render_research_lab_v4
    for name, fn in (("14 · NLP Benchmark", render_benchmark), ("15 · Survey Design", render_survey_design),
                    ("16 · Validation & Governance", render_research_grade_validation)):
        if name not in sections:
            sections.append(name)
        routes[name] = fn





# 8. SESSION STATE + CALLBACKS + TTL
# =============================================================================

def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "quiz_completed": False, "user_stories": [], "story_textarea": "",
        "last_story_analysis": None, "last_story_text": "",
        "coding_index": 0, "coding_answers": {}, "coding_completed": False,
        "intervention_before": None, "intervention_after": None,
        "intervention_stage": "before", "intervention_choice": None,
        "validation_assignments": {}, "current_section": SECTIONS[0],
        "session_start": datetime.now(), "flash": None, "_last_activity": time.time(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


# TTL cleanup — clear all sensitive story and coding state consistently.
if time.time() - st.session_state.get("_last_activity", time.time()) > SESSION_TTL_SECONDS:
    st.session_state.update({
        "user_stories": [],
        "last_story_analysis": None,
        "last_story_text": "",
        "story_textarea": "",
        "coding_answers": {},
        "validation_assignments": {},
    })
    st.session_state.pop("quiz_results", None)
    st.session_state["quiz_completed"] = False
    st.session_state["flash"] = "Session cleared after 30 minutes of inactivity."
st.session_state["_last_activity"] = time.time()


def goto(section: str) -> None:
    st.session_state["current_section"] = section


def reset_session() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    init_session_state()


def clear_story() -> None:
    st.session_state["story_textarea"] = ""
    st.session_state["last_story_analysis"] = None
    st.session_state["last_story_text"] = ""


def share_story() -> None:
    analysis = st.session_state.get("last_story_analysis")
    text = st.session_state.get("last_story_text", "")
    if not analysis or not text or analysis.get("crisis"):
        return
    if detect_pii(text):
        return
    st.session_state["user_stories"].append({
        "text": text, "analysis": analysis,
        "timestamp": datetime.now().isoformat(),
        "sha256": analysis["sha256"],
    })
    st.session_state["story_textarea"] = ""
    st.session_state["last_story_analysis"] = None
    st.session_state["last_story_text"] = ""
    st.session_state["flash"] = "✓ Story added to this session."


def restart_coding() -> None:
    for k in [k for k in st.session_state if str(k).startswith("code_")]:
        del st.session_state[k]
    st.session_state["coding_index"] = 0
    st.session_state["coding_answers"] = {}
    st.session_state["coding_completed"] = False


def coding_save(headline_id: str, idx: int) -> None:
    st.session_state["coding_answers"][headline_id] = {
        item["code"]: int(bool(st.session_state.get(f"code_{idx}_{item['code']}", False)))
        for item in MEDIA_CODEBOOK
    }
    st.session_state["coding_index"] = max(idx + 1, st.session_state["coding_index"])


def coding_skip(idx: int) -> None:
    st.session_state["coding_index"] = idx + 1


def coding_back() -> None:
    st.session_state["coding_index"] = max(0, st.session_state["coding_index"] - 1)


def intervention_set(stage: str, **payload: Any) -> None:
    for k, v in payload.items():
        st.session_state[k] = v
    st.session_state["intervention_stage"] = stage


# =============================================================================
# 9. MODULE — HOME
# =============================================================================

def render_home() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">GLOBAL · MENTAL HEALTH · STORYTELLING · RESEARCH</div>
            <div class="hero-title">THE NEUROMETRIC GAZE</div>
            <div class="hero-subtitle">BEYOND THE UNHEARD</div>
            <p class="hero-quote">“Perhaps the deepest injustice is not that a person is misunderstood, but that the world mistakes its own inability to understand them for the truth about who they are.”</p>
            <p class="hero-attribution">A research principle · Communication, perception & lived experience</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### What would you like to do?")
    cards = [
        ("card-teal", "01 · 3 min", "Write Your Story",
         "Anonymous. Theme and tone analysis (EN + AZ).", "Write →", "02 · Write Your Story"),
        ("card-amber", "02 · 2 min", "See Your Profile",
         "8-item self-reflection. Radar profile.", "Profile →", "03 · Your Profile"),
        ("card-teal", "03 · 5 min", "Media Coding Game",
         "Practice coding 8 illustrative headlines against an answer key.", "Play →", "04 · Media Coding Game"),
        ("card-amber", "04 · 3 min", "Intervention Simulator",
         "Experience a media intervention.", "Simulate →", "06 · Intervention Simulator"),
    ]
    for col, (cls, kick, title, body, label, target) in zip(st.columns(4), cards):
        with col:
            st.markdown(
                f'<div class="{cls}"><div class="kicker">{kick}</div>'
                f'<h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True,
            )
            st.button(label, key=f"home_to_{target[:2]}", on_click=goto,
                      args=(target,), **STRETCH)

    st.divider()
    st.markdown("### Version 9.3 — research prototype updates")
    st.markdown("""
    - Crisis/distress is a separate theme and safety signal, never automatically classified as stigma.
    - Crisis text suppresses lexical sentiment scoring instead of forcing a misleading positive/negative score.
    - Context-aware sentence audit separates reported stigma, past self-belief, rejection and potential endorsement.
    - Discourse-level belief-change detection links an earlier belief to later contextual rejection.
    - Passive disappearance language is flagged cautiously as possible distress, not as proof of suicidal intent.
    - Added published trial, meta-analysis, scale-validation and lived-experience source library.
    """)

    st.markdown("### The research question")
    info_box(
        "<strong>How do media narratives shape mental health stigma, public understanding, "
        "and help-seeking intentions across different cultures, and how can evidence-based "
        "storytelling create positive change?</strong>"
    )
    pull_quote("Stigma lives not in the numbers, but in the silences.")

    st.markdown("### What this platform is — and is not")
    c1, c2 = st.columns(2)
    with c1:
        success_box(
            "<strong>What we do:</strong><br>"
            "• Ground in validated instruments (MHLS, RIBS, PSOSH, MHSAS, ISMI)<br>"
            "• Report N, effect size, and 95% CI<br>"
            "• Label all synthetic data clearly as SYNTHETIC<br>"
            "• Distinguish preprints from review-level evidence<br>"
            "• Show XAI evidence for every theme classification<br>"
            "• Screen stories for personal identifiers"
        )
    with c2:
        danger_box(
            "<strong>What we do NOT do:</strong><br>"
            "• No clinical diagnosis, no individual risk scores<br>"
            "• No fabricated indices<br>"
            "• No causal claims from cross-sectional data<br>"
            "• No intervention effects without a control group"
        )

    st.divider()
    st.markdown("### This session at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stories shared", len(st.session_state["user_stories"]))
    c2.metric("Profile completed", "Yes" if st.session_state["quiz_completed"] else "No")
    c3.metric("Coding game", "Yes" if st.session_state["coding_completed"] else "No")
    c4.metric("Session start", st.session_state["session_start"].strftime("%H:%M"))


# =============================================================================
# 10. MODULE — WRITE YOUR STORY
# =============================================================================

V6_VERSION = "7.1"
V6_REPORTING_RX = re.compile(
    r"\b(?:reported|reports|said|says|told|wrote|writes|claimed|claims|described|describes|"
    r"argued|argues|believed|believes|thought|thinks|according to|commentator|reader|readers|"
    r"respondent|participant|expert|researcher|researchers|the article|the report|the headline)\b",
    re.I,
)
V6_QUOTE_RX = re.compile(r"[\"“”‘’][^\"“”‘’]{2,}[\"“”‘’]")
V6_REVERSAL_RX = re.compile(
    r"\b(?:i|we|he|she|they|it)\s+(?:used to|once)\b.{0,100}\b(?:but|however|now)\b.{0,80}\b"
    r"(?:no longer|don't|do not|doesn't|does not|didn't|did not|never|not)\b"
    r"|\b(?:no longer believe|no longer think|do not believe|don't believe|did not believe|"
    r"don't think|do not think|changed my mind|used to believe)\b"
    r"|\b(?:i|we)\s+(?:thought|believed|assumed|used to think|used to believe)\b.{0,120}\b(?:but|however|now)\b.{0,100}\b(?:know|realize|realise|understand|see|recognize|recognise|learned|learnt|not|never|wrong|misleading|false|incorrect)\b"
    r"|\b(?:i|we)\s+(?:realized|realised|understood|learned|learnt)\b.{0,100}\b(?:previous|former|earlier|old)\s+(?:beliefs?|assumptions?|views?|ideas?)\b.{0,60}\b(?:wrong|false|misleading|incorrect)\b"
    r"|\bmy\s+(?:(?:previous|former|earlier|old)\s+)?(?:beliefs?|assumptions?|views?|ideas?)\s+(?:were|are)\s+(?:wrong|false|misleading|incorrect)\b",
    re.I,
)
V6_CURRENT_SELF_RX = re.compile(
    r"\b(?:i|we)\s+(?:am|feel|felt|think|believe|know|consider)\b.{0,70}\b"
    r"(?:ashamed|weak|broken|worthless|a burden|disgrace|afraid to seek help)\b|"
    r"\b(?:my|our)\s+(?:mental illness|condition|anxiety|depression)\b.{0,60}\b"
    r"(?:makes me|make me|means i am|means we are)\b.{0,40}\b(?:weak|dangerous|worthless|a burden)\b",
    re.I,
)
V6_CRITIQUE_RX = re.compile(
    r"\b(?:challeng\w*|critic\w*|question\w*|reject\w*|disput\w*|condemn\w*|"
    r"misleading|harmful|false|untrue|stereotyp\w*|discriminat\w*|prejudic\w*|"
    r"should avoid|must avoid|rather than|not support\w*|does not support|did not support|"
    r"no longer|not representative|person[- ]cent(?:red|ered)|with dignity|inclusive)\b",
    re.I,
)
V6_ENDORSE_RX = re.compile(
    r"\b(?:people with (?:depression|mental health conditions|mental illness)|the mentally ill|"
    r"depressed people|patients)\s+(?:are|is|should be|must be|cannot|can't)\s+"
    r"(?:dangerous|violent|unreliable|weak|lazy|crazy|a burden|avoided|excluded)\b|"
    r"\b(?:asking for|seeking|getting) (?:psychological )?(?:help|support|therapy)\s+"
    r"(?:is|means)\s+(?:a sign of )?(?:weakness|shame|disgrace)\b",
    re.I,
)
V6_PUBLICATION_CRITIQUE_RX = re.compile(
    r"^\s*(?:the )?(?:article|report|editorial|journalism|headline|publication)\b.{0,120}\b"
    r"(?:did not support|does not support|challeng\w*|question\w*|critic\w*|warn\w*|"
    r"emphas\w*|reject\w*|condemn\w*)\b|"
    r"\bresponsible journalism\b.{0,100}\b(?:should|must)\s+avoid\b",
    re.I,
)
V6_NEGATION_RX = re.compile(
    r"\b(?:not|never|no|without|cannot|can't|doesn't|does not|didn't|did not|isn't|is not|"
    r"aren't|are not|rather than|instead of|no longer)\b",
    re.I,
)
V6_THEME_LABELS = {
    "reported_stigma": "Reported stigma (not necessarily endorsed)",
    "critical": "Critical / anti-stigma framing",
    "endorsing": "Potentially endorsing stigma",
    "self_stigma": "Self-directed stigma (current; requires review)",
    "reversal": "Belief change / rejection of prior stigma",
}


def _v6_quote_or_reported(sentence: str) -> bool:
    if V6_QUOTE_RX.search(sentence):
        return True
    f = fold(sentence)
    # First-person reflection is not third-party attribution.
    if re.search(r"\b(?:i|we|my|our)\s+(?:thought|think|believed|believe|realized|realised|learned|learnt)\b", f):
        return False
    return bool(re.search(
        r"\b(?:my father|my mother|my parent|my friend|my brother|my sister|he|she|they|people|the article|the report|the headline|a respondent|a participant|the researcher)\b.{0,80}\b(?:said|says|told|wrote|writes|claimed|claims|reported|reports|believed|believes|thought|thinks)\b|\baccording to\b",
        f))


def _v6_sentence_classify(sentence: str) -> Dict[str, Any]:
    """Classify a sentence while keeping source, stance and time separate."""
    f = fold(sentence)
    stigma_matches = []
    for rx in (STIGMA_GENERIC_RX, STIGMA_SELF_RX):
        stigma_matches.extend(m.group(0) for m in rx.finditer(f))
    # Add common descriptors that may not exist in the legacy phrase list.
    for term in ("dangerous", "unreliable", "incapable", "weak", "weakness", "burden"):
        if re.search(rf"\b{re.escape(term)}\b", f, re.I) and term not in stigma_matches:
            stigma_matches.append(term)
    stigma_matches = list(dict.fromkeys(stigma_matches))

    reported = _v6_quote_or_reported(sentence)
    reversal = bool(V6_REVERSAL_RX.search(sentence))
    critique = bool(V6_CRITIQUE_RX.search(sentence))
    endorsement = bool(V6_ENDORSE_RX.search(sentence))
    negated = bool(V6_NEGATION_RX.search(f))
    first_person = bool(re.search(r"\b(?:i|we|my|our)\b", f))
    current_self = bool(V6_CURRENT_SELF_RX.search(sentence)) and not reversal

    if reversal:
        label = "critical_or_reported"
        reason = "prior belief explicitly reversed; current endorsement not inferred"
        temporal = "past belief → current rejection/change"
    elif endorsement and not reported and not negated and not critique:
        label = "endorsing"
        reason = "explicit generalising stigma claim without detected reporting or rejection frame"
        temporal = "current / unspecified"
    elif stigma_matches and (reported or critique or negated):
        label = "critical_or_reported"
        reason = "stigma expression is attributed, quoted, challenged or negated"
        temporal = "reported / negated / challenged"
    elif current_self and stigma_matches:
        label = "self_referential"
        reason = "first-person current self-directed stigma cue; human review required"
        temporal = "current self-reference"
    elif stigma_matches:
        label = "unclear"
        reason = "stigma-related wording detected but source or stance is unresolved"
        temporal = "unclear"
    else:
        label = "none"
        reason = "no stigma-related expression detected"
        temporal = "not applicable"

    # A reported speaker is never automatically treated as the article's author.
    if reported:
        speaker = "reported / quoted source (exact identity uncertain)"
    elif first_person:
        speaker = "first-person narrator (identity/author equivalence unverified)"
    else:
        speaker = "narrative / editorial voice (heuristic)"

    anti_cues = [m.group(0) for m in V6_CRITIQUE_RX.finditer(sentence)]
    if reversal:
        anti_cues.append("explicit reversal of prior belief")
    return {
        "label": label, "reason": reason, "speaker": speaker,
        "temporal_status": temporal, "reported_or_quoted": reported,
        "reversal_detected": reversal, "stigma_phrases": stigma_matches[:8],
        "anti_cues": list(dict.fromkeys(anti_cues))[:8],
        "endorsement_pattern": bool(endorsement and label == "endorsing"),
    }


def _analyze_story_text_v6(text: str) -> Dict[str, Any]:
    """Transparent exploratory analysis. Crisis, stigma, stance and tone are separate constructs."""
    raw = str(text or "").strip()
    spans = _sentence_spans(raw)
    per = [(sentence, _v6_sentence_classify(sentence), assess_crisis(sentence))
           for _, _, sentence in spans]
    n_sent = len(per)
    words = TOKEN_RE.findall(fold(raw))
    unique = set(words)
    themes: Dict[str, int] = {}
    evidence: Dict[str, List[str]] = {}
    stigma_ev: List[Dict[str, str]] = []
    anti_ev: List[Dict[str, str]] = []
    crisis_ev: List[Dict[str, str]] = []
    sentence_stances: List[Dict[str, Any]] = []
    stance_counts = {"endorsing": 0, "critical_or_reported": 0,
                     "self_referential": 0, "unclear": 0,
                     "crisis_self_distress": 0, "crisis_possible": 0,
                     "crisis_informational": 0, "none": 0}
    editorial_critical = editorial_endorsing = current_self = 0
    reversal_count = 0
    pos = neg = 0
    crisis = assess_crisis(raw)

    for sentence, result, crisis_result in per:
        label = result["label"]
        if label in stance_counts:
            stance_counts[label] += 1
        if result["reversal_detected"]:
            reversal_count += 1
        if label == "endorsing":
            editorial_endorsing += 1
        if label == "self_referential":
            current_self += 1
        publication_critique = bool(V6_PUBLICATION_CRITIQUE_RX.search(sentence))
        unquoted_narrative_critique = bool(result["anti_cues"]) and not result["reported_or_quoted"]
        if result["reversal_detected"] or publication_critique or unquoted_narrative_critique:
            editorial_critical += 1

        for phrase in result["stigma_phrases"]:
            stigma_ev.append({"phrase": phrase, "context": sentence[:300], "stance": label,
                              "speaker": result["speaker"], "temporal_status": result["temporal_status"]})
            themes["Stigma"] = themes.get("Stigma", 0) + 1
            evidence.setdefault("Stigma", []).append(f"{phrase} — “{sentence[:260]}”")
        if label == "critical_or_reported" and result["stigma_phrases"]:
            themes["Reported / challenged stigma"] = themes.get("Reported / challenged stigma", 0) + 1
        if label == "self_referential":
            themes["Self-stigma / Shame"] = themes.get("Self-stigma / Shame", 0) + 1
        if result["anti_cues"]:
            themes["Anti-stigma / Empowerment"] = themes.get("Anti-stigma / Empowerment", 0) + len(result["anti_cues"])
            for cue in result["anti_cues"]:
                anti_ev.append({"phrase": cue, "context": sentence[:300], "speaker": result["speaker"]})
                evidence.setdefault("Anti-stigma / Empowerment", []).append(f"{cue} — “{sentence[:260]}”")
        if result["reversal_detected"]:
            themes["Belief change / Reversal"] = themes.get("Belief change / Reversal", 0) + 1
            evidence.setdefault("Belief change / Reversal", []).append(sentence[:280])

        # Crisis/distress is an independent safety signal. Do NOT relabel it as stigma.
        if crisis_result["flagged"]:
            for match in crisis_result["matches"]:
                crisis_ev.append({"phrase": match["phrase"], "context": sentence[:300],
                                  "level": match["level"]})
            themes["Crisis / Distress"] = themes.get("Crisis / Distress", 0) + len(crisis_result["matches"])
            evidence.setdefault("Crisis / Distress", []).extend(
                f"{m['phrase']} — “{sentence[:260]}”" for m in crisis_result["matches"][:4])
            c_level = crisis_result["level"]
            c_label = {"first_person": "crisis_self_distress", "possible": "crisis_possible",
                       "informational": "crisis_informational"}.get(c_level, "crisis_possible")
            stance_counts[c_label] = stance_counts.get(c_label, 0) + 1
        else:
            c_level, c_label = "none", "none"
            stance_counts["none"] += 1

        f = fold(sentence)
        for theme, rx in THEME_RX.items():
            hits = [m.group(0) for m in rx.finditer(f)]
            if hits:
                themes[theme] = themes.get(theme, 0) + len(hits)
                evidence.setdefault(theme, []).extend(f"{h} — “{sentence[:260]}”" for h in hits[:3])
        toks = TOKEN_RE.findall(f)
        pos += sum(1 for t in toks if t in POS_EN or (len(t) >= 4 and t.startswith(POS_AZ)))
        neg += sum(1 for t in toks if t in NEG_EN_LEX or (len(t) >= 4 and t.startswith(NEG_AZ)))
        sentence_stances.append({
            "sentence": sentence[:400], "stance": label, "reason": result["reason"],
            "speaker": result["speaker"], "temporal_status": result["temporal_status"],
            "reported_or_quoted": result["reported_or_quoted"],
            "reversal_detected": result["reversal_detected"],
            "crisis_level": c_level, "crisis_label": c_label,
            "crisis_phrases": [m["phrase"] for m in crisis_result["matches"]],
        })

    if editorial_endorsing and editorial_critical:
        direction, stance = "mixed / conflicting editorial cues", "mixed — human review required"
    elif editorial_endorsing:
        direction, stance = "potentially endorsing", "potentially endorsing stigmatizing claims (heuristic)"
    elif editorial_critical:
        direction, stance = "critical / anti-stigma", "critical of stigma / supportive of inclusion (heuristic)"
    elif current_self:
        direction, stance = "possible self-directed stigma", "possible current self-directed stigma; narrator is not assumed to be author"
    elif stigma_ev:
        direction, stance = "stigma reported or mentioned; author stance unclear", "reported / mentioned; author stance not established"
    elif anti_ev:
        direction, stance = "supportive / inclusive cues", "supportive / inclusive framing (heuristic)"
    else:
        direction, stance = "no explicit stigma cue detected", "no clear stigma-related stance detected"

    # Never infer emotional polarity from a crisis phrase. Withhold lexical score when evidence is sparse.
    if crisis["flagged"]:
        tone, tone_score = "crisis-related content detected — sentiment withheld", None
    elif pos + neg < 2:
        tone, tone_score = "insufficient lexical evidence", None
    else:
        tone_score = round((pos + 1) / (pos + neg + 2) * 100, 1)
        tone = "mixed lexical balance" if pos and neg else (
            "positive lexical balance" if tone_score >= 60 else
            "negative lexical balance" if tone_score <= 40 else "mixed lexical balance")

    n_words = len(words)
    return {
        "n_words": n_words, "n_chars": len(raw), "n_unique": len(unique), "n_sentences": max(1, n_sent),
        "avg_words_per_sentence": round(n_words / max(1, n_sent), 1),
        "themes": themes, "theme_evidence": {k: v[:10] for k, v in evidence.items()},
        "tone": tone, "tone_score": tone_score,
        "tone_measure": "small lexical polarity dictionary; score withheld for crisis text or fewer than two lexical hits",
        "positive_hits": pos, "negative_hits": neg,
        "stigma_present": bool(stigma_ev), "stigma_direction": direction,
        "stigma_evidence": stigma_ev[:30], "anti_stigma_evidence": anti_ev[:30],
        "crisis_evidence": crisis_ev[:30],
        "author_stance": stance, "crisis": crisis["flagged"], "crisis_assessment": crisis,
        "reading_seconds": max(15, int(n_words / 200 * 60)), "sha256": sha256_text(raw),
        "method": "V7 transparent sentence-level heuristic; crisis/stigma/tone are separate; human review required",
        "engine_version": V6_VERSION, "language": detect_language(raw), "pii": detect_pii(raw),
        "sentence_stances": sentence_stances, "stance_counts": stance_counts,
        "negated_theme_hits": [], "editorial_critical_sentences": editorial_critical,
        "editorial_endorsing_sentences": editorial_endorsing,
        "belief_reversals_detected": reversal_count,
        "validation_status": "UNVALIDATED — no independent human-labelled real-world corpus",
    }


def run_engine_regression_tests_legacy() -> pd.DataFrame:
    """Small hand-written software regression suite; never report as empirical accuracy."""
    positive = [
        "I want to die.", "I want to end my life.", "I am going to kill myself.",
        "I feel suicidal.", "I do not want to live.", "I wish I were dead.",
        "I want to disappear.", "I cannot go on.", "I have no reason to live.",
        "I want to hurt myself.", "Özümü öldürmək istəyirəm.", "Yaşamaq istəmirəm.",
        "Həyatıma son vermək istəyirəm.", "Özümə zərər vermək istəyirəm.",
    ]
    negative = [
        "I could die laughing.", "The movie was so funny I nearly died laughing.",
        "The study discusses suicide prevention statistics.",
        "The article explains how suicide prevention hotlines work.",
        "We need better mental health education and support.",
    ]
    rows = []
    for text_value in positive:
        result = analyze_story_text(text_value)
        ok = bool(result["crisis"]) and result["crisis_assessment"]["level"] == "first_person" and result["tone_score"] is None and result["themes"].get("Crisis / Distress", 0) > 0 and not result["stigma_present"]
        rows.append({"test_type": "positive crisis phrase", "text": text_value, "expected": "crisis flagged; first-person; tone withheld; crisis theme; not stigma", "result": result["crisis_assessment"]["level"], "passed": ok})
    for text_value in negative:
        result = analyze_story_text(text_value)
        expected_level = "informational" if "suicide" in text_value.lower() else "none"
        ok = (result["crisis_assessment"]["level"] == expected_level)
        rows.append({"test_type": "context / false-positive check", "text": text_value, "expected": expected_level, "result": result["crisis_assessment"]["level"], "passed": ok})
    reversal_cases = [
        "I thought I was weak, but now I know I'm not.",
        "After reading recovery stories, I realised my previous assumptions were wrong.",
    ]
    for text_value in reversal_cases:
        result = analyze_story_text(text_value)
        rows.append({"test_type": "belief-reversal check", "text": text_value, "expected": "at least one reversal", "result": result["belief_reversals_detected"], "passed": result["belief_reversals_detected"] > 0})
    context_cases = [
        ("My relative said that people with depression are dangerous.", "reported_stigma"),
        ("I am weak because I have depression.", "possible_self_stigma"),
        ("People with depression are dangerous.", "potentially_endorsing_stigma"),
        ("I believed asking for help was weakness. Later, I understood that asking for help is not weakness.", "reversal"),
    ]
    for text_value, expected in context_cases:
        result = analyze_story_text(text_value)
        labels = [x.get("stance") for x in result.get("sentence_stances", [])]
        if expected == "reversal":
            passed = result.get("belief_reversals_detected", 0) > 0
            actual = result.get("belief_reversals_detected", 0)
        else:
            passed = expected in labels
            actual = ", ".join(labels)
        rows.append({"test_type": "context / source / stance check", "text": text_value, "expected": expected, "result": actual, "passed": passed})
    return pd.DataFrame(rows)



# =============================================================================
# V7.1 CONTEXT-AWARE ANALYSIS LAYER
# =============================================================================
# This layer deliberately separates (1) the presence of a stigma expression,
# (2) who expressed it, (3) whether it is endorsed/rejected/reported, and
# (4) whether the narrator's belief changes over the surrounding discourse.
# It remains a transparent heuristic; it is not a validated language model.

V71_PAST_BELIEF_RX = re.compile(
    r"\b(?:i|we)\s+(?:once\s+|used\s+to\s+)?(?:believed?|thought|assumed|felt)\b", re.I)
V71_CHANGE_CUE_RX = re.compile(
    r"\b(?:i|we)\s+(?:have\s+)?(?:learned|learnt|realized|realised|understood|discovered)\b|"
    r"\b(?:now\s+i\s+(?:know|understand|believe)|i\s+no\s+longer\s+believe|"
    r"my\s+understanding\s+has\s+changed|i\s+see\s+it\s+differently|began\s+understanding|came\s+to\s+understand|started\s+to\s+understand)\b", re.I)
V71_REJECTION_RX = re.compile(
    r"\b(?:not\s+(?:a\s+)?(?:sign\s+of\s+)?weakness|not\s+surrender|"
    r"not\s+(?:a\s+)?moral\s+failures?|not\s+(?:the\s+)?evidence\s+of\s+weakness|"
    r"not\s+evidence\s+of\s+weakness|does\s+not\s+mean\s+weakness|"
    r"asking\s+for\s+help\s+is\s+not|seeking\s+help\s+is\s+not|"
    r"deserve\s+to\s+be\s+heard|not\s+ashamed|not\s+something\s+to\s+be\s+ashamed)\b", re.I)
V71_REPORTING_RX = re.compile(
    r"\b(?:my\s+(?:father|mother|parent|friend|brother|sister|relative|teacher|doctor)|"
    r"(?:he|she|they|someone|a\s+relative|one\s+relative|people|society|the\s+article|the\s+report))\b"
    r".{0,100}\b(?:said|says|told|claimed|believed|thought|called|suggested|argued|wrote)\b", re.I)
V71_SELF_BELIEF_RX = re.compile(
    r"\b(?:i|we)\s+(?:am|was|feel|felt|believe|believed|think|thought)\b.{0,100}\b"
    r"(?:weak|ashamed|worthless|a\s+burden|lazy|crazy|failure|disgrace)\b", re.I)
V71_PASSIVE_DISTRESS_RX = re.compile(
    r"\b(?:thought\s+about\s+disappearing|thought\s+that\s+disappearing|"
    r"disappearing\s+would\s+make\s+everything\s+easier|wish\s+to\s+disappear|"
    r"wanted\s+to\s+disappear|want\s+to\s+disappear)\b", re.I)
V71_STIGMA_TOPIC_RX = re.compile(
    r"\b(?:weak|weakness|shame|ashamed|stigma|help|therapy|mental\s+health|"
    r"depression|illness|moral\s+failure|judg(?:e|ed|ment))\b", re.I)

def _v71_sentence_classify(sentence: str) -> Dict[str, Any]:
    """Context-sensitive sentence annotation with conservative attribution."""
    f = fold(sentence)
    phrases = []
    for rx in (STIGMA_GENERIC_RX, STIGMA_SELF_RX):
        phrases.extend(m.group(0) for m in rx.finditer(f))
    # Include contextual formulations that are often missed by the base lexicon.
    if re.search(r"\bsign\s+of\s+weakness\b", f, re.I):
        phrases.append("sign of weakness")
    # Collapse nested matches such as 'weakness' inside 'sign of weakness'.
    unique_phrases = sorted(set(phrases), key=len, reverse=True)
    phrases = []
    for phrase in unique_phrases:
        if not any(phrase in existing or existing in phrase for existing in phrases):
            phrases.append(phrase)
    phrases = phrases[:10]

    reported = bool(V71_REPORTING_RX.search(sentence))
    quote_present = bool(V6_QUOTE_RX.search(sentence))
    first_person = bool(re.search(r"\b(?:i|we|my|our)\b", f))
    past_belief = bool(V71_PAST_BELIEF_RX.search(sentence))
    explicit_rejection = bool(V71_REJECTION_RX.search(sentence))
    current_self = bool(V71_SELF_BELIEF_RX.search(sentence))
    endorsement = bool(V6_ENDORSE_RX.search(sentence))

    if past_belief and phrases:
        label = "past_self_stigma_belief"
        reason = "stigma-related belief is framed as a past belief; current endorsement is not inferred"
        temporal = "past belief"
    elif reported and phrases:
        label = "reported_stigma"
        reason = "stigma expression is attributed to another speaker/source, not automatically to the narrator"
        temporal = "reported / attributed"
    elif explicit_rejection and phrases:
        label = "rejected_stigma"
        reason = "stigma proposition is explicitly rejected or negated in context"
        temporal = "current rejection"
    elif endorsement and not reported:
        label = "potentially_endorsing_stigma"
        reason = "generalising stigma proposition detected without an attribution or rejection cue"
        temporal = "current / unspecified"
    elif current_self and phrases:
        label = "possible_self_stigma"
        reason = "first-person self-directed negative belief; requires human review"
        temporal = "current self-reference"
    elif phrases:
        label = "stigma_mentioned_context_unclear"
        reason = "stigma-related wording is present but endorsement/source cannot be resolved confidently"
        temporal = "uncertain"
    else:
        label = "no_stigma_expression_detected"
        reason = "no stigma expression matched in this sentence"
        temporal = "not applicable"

    if reported:
        speaker = "other / reported source (identity inferred from wording; verify manually)"
    elif first_person:
        speaker = "first-person narrator (identity not verified)"
    else:
        speaker = "narrative voice / unspecified source"

    anti_cues = []
    if explicit_rejection:
        anti_cues.append("explicit rejection / negation")
    if re.search(r"\b(?:challenge|challenged|criticise|criticize|harmful|stigma|stereotype|discrimination)\b", f):
        anti_cues.append("critical or anti-stigma framing cue")
    return {
        "label": label, "reason": reason, "speaker": speaker,
        "temporal_status": temporal, "reported_or_quoted": bool(reported or quote_present),
        "reversal_detected": False, "stigma_phrases": phrases,
        "anti_cues": anti_cues, "endorsement_pattern": label == "potentially_endorsing_stigma",
    }

# Replace the earlier classifier at runtime before the story module is rendered.
_v6_sentence_classify = _v71_sentence_classify

_base_analyze_story_text_v71 = _analyze_story_text_v6
def _analyze_story_text_v71(text: str) -> Dict[str, Any]:
    """V7.1 context-aware heuristic; discourse-level reversal scan is conservative."""
    result = _base_analyze_story_text_v71(text)
    sentences = [x[2] for x in _sentence_spans(str(text or ""))]
    rows = result.get("sentence_stances", [])

    # Detect a change across adjacent sentences: a past self-belief followed by
    # an explicit learning/rejection statement. This catches natural prose, not
    # only the template 'I thought X, but now I know Y'.
    reversal_pairs = []
    for i, sentence in enumerate(sentences):
        # Explicit within-sentence contrast remains supported as a separate pattern.
        if V6_REVERSAL_RX.search(sentence):
            reversal_pairs.append({
                "prior_belief_sentence": sentence[:350],
                "change_evidence": sentence[:350],
                "interpretation": "explicit within-sentence belief reversal; human review required",
            })
            continue
        if not V71_PAST_BELIEF_RX.search(sentence) or not _v71_sentence_classify(sentence)["stigma_phrases"]:
            continue
        window = sentences[i:min(len(sentences), i + 13)]
        later = " ".join(window[1:])
        change_candidates = [s for s in window[1:]
                             if V71_STIGMA_TOPIC_RX.search(s)
                             and (V71_CHANGE_CUE_RX.search(s) or V71_REJECTION_RX.search(s))]
        if change_candidates:
            reversal_pairs.append({
                "prior_belief_sentence": sentence[:350],
                "change_evidence": change_candidates[0][:350],
                "interpretation": "possible discourse-level belief change; human review required",
            })

    # Mark relevant sentence rows without erasing their sentence-level evidence.
    for row in rows:
        row.setdefault("source_type", "reported speaker" if str(row.get("speaker", "")).startswith("other / reported") else "narrator / narrative")
        row.setdefault("uncertainty", "heuristic; review context")
    for pair in reversal_pairs:
        for row in rows:
            if row.get("sentence", "") == pair["prior_belief_sentence"]:
                row["reversal_detected"] = True
                row["reason"] = "past stigma-related belief linked to later change/rejection statement"
                row["temporal_status"] = "past belief → later change (document-level link)"

    result["belief_reversals_detected"] = len(reversal_pairs)
    result["belief_reversal_evidence"] = reversal_pairs
    if reversal_pairs:
        result["themes"]["Belief change / Reversal"] = len(reversal_pairs)
        result["theme_evidence"]["Belief change / Reversal"] = [
            f"Prior: {p['prior_belief_sentence']} | Change: {p['change_evidence']}" for p in reversal_pairs
        ]

    # Ensure the audit is never silently omitted: one row per sentence, including
    # neutral sentences and an explicit 'no cue' explanation.
    if len(rows) != len(sentences):
        rows = []
        for sentence in sentences:
            classified = _v71_sentence_classify(sentence)
            crisis_row = assess_crisis(sentence)
            rows.append({
                "sentence": sentence[:400], "stance": classified["label"],
                "reason": classified["reason"], "speaker": classified["speaker"],
                "temporal_status": classified["temporal_status"],
                "reported_or_quoted": classified["reported_or_quoted"],
                "reversal_detected": False, "crisis_level": crisis_row["level"],
                "crisis_label": crisis_row["level"],
                "crisis_phrases": [m["phrase"] for m in crisis_row["matches"]],
                "source_type": "reported speaker" if str(classified["speaker"]).startswith("other / reported") else "narrator / narrative",
                "uncertainty": "heuristic; review context",
            })
        result["sentence_stances"] = rows

    # Crisis detection remains separate from stigma and sentiment. Distinguish
    # explicit self-harm language from ambiguous passive disappearance language.
    raw_crisis = assess_crisis(text)
    if V71_PASSIVE_DISTRESS_RX.search(str(text or "")) and not raw_crisis["flagged"]:
        raw_crisis = {
            "flagged": True, "level": "possible",
            "matches": [{"phrase": V71_PASSIVE_DISTRESS_RX.search(str(text)).group(0),
                         "level": "possible", "context": str(text)[:240],
                         "quoted_or_reported": False}],
            "notice": "Ambiguous passive distress wording; not evidence of intent or imminence.",
        }
    result["crisis_assessment"] = raw_crisis
    result["crisis"] = bool(raw_crisis["flagged"])
    if raw_crisis["flagged"]:
        result["tone"] = "crisis-related content detected — sentiment withheld"
        result["tone_score"] = None
        result["themes"]["Crisis / Distress"] = max(1, len(raw_crisis.get("matches", [])))
        result["theme_evidence"]["Crisis / Distress"] = [
            f"{m['phrase']} — context review required" for m in raw_crisis.get("matches", [])[:10]
        ]
        # Put the passive-distress signal on the sentence that contains it.
        for row in result.get("sentence_stances", []):
            match = V71_PASSIVE_DISTRESS_RX.search(row.get("sentence", ""))
            if match:
                row["crisis_level"] = "possible"
                row["crisis_label"] = "possible passive distress (not intent assessment)"
                row["crisis_phrases"] = [match.group(0)]

    # Rebuild theme counts for context labels. Reported speech alone is not
    # counted as narrator endorsement; rejection is separately visible.
    audit_rows = result.get("sentence_stances", [])
    labels = [r.get("stance", "") for r in audit_rows]
    reported_count = sum(1 for label in labels if label == "reported_stigma")
    rejected_count = sum(1 for label in labels if label == "rejected_stigma")
    self_stigma_count = sum(1 for label in labels if label == "possible_self_stigma")
    if reported_count + rejected_count:
        result["themes"]["Reported / challenged stigma"] = reported_count + rejected_count
        result["theme_evidence"]["Reported / challenged stigma"] = [
            f"{item.get('phrase', '')} — {item.get('context', '')}"
            for item in result.get("stigma_evidence", [])
            if item.get("stance") in {"reported_stigma", "rejected_stigma"}
        ][:10]
    if self_stigma_count:
        result["themes"]["Self-stigma / Shame"] = self_stigma_count
        result["theme_evidence"]["Self-stigma / Shame"] = [
            f"{item.get('phrase', '')} — {item.get('context', '')}"
            for item in result.get("stigma_evidence", []) if item.get("stance") == "possible_self_stigma"
        ][:10]
    has_endorsement = "potentially_endorsing_stigma" in labels
    if has_endorsement:
        result["themes"]["Potentially endorsing stigma"] = labels.count("potentially_endorsing_stigma")
        result["theme_evidence"]["Potentially endorsing stigma"] = [
            row.get("sentence", "") for row in audit_rows if row.get("stance") == "potentially_endorsing_stigma"
        ][:10]
    has_rejection = "rejected_stigma" in labels or bool(reversal_pairs)
    has_reported = "reported_stigma" in labels
    has_self = "possible_self_stigma" in labels
    if has_endorsement and has_rejection:
        result["stigma_direction"] = "mixed cues — endorsement and rejection both present; human review required"
        result["author_stance"] = "mixed / unresolved (heuristic)"
    elif has_endorsement:
        result["stigma_direction"] = "potentially endorsing stigma"
        result["author_stance"] = "potentially endorsing stigmatizing claims (heuristic)"
    elif has_rejection or reversal_pairs:
        result["stigma_direction"] = "critical / anti-stigma"
        result["author_stance"] = "critical of stigma / supportive of inclusion (heuristic)"
    elif has_self:
        result["stigma_direction"] = "possible self-directed stigma"
        result["author_stance"] = "possible self-directed stigma; human review required"
    elif has_reported:
        result["stigma_direction"] = "stigma reported / attributed; narrator stance not established"
        result["author_stance"] = "reported stigma; author stance unclear"
    # Rebuild audit stance counts to prevent crisis labels being mixed into stigma.
    counts = {}
    for row in audit_rows:
        label = row.get("stance", "unknown")
        counts[label] = counts.get(label, 0) + 1
        crisis_level = row.get("crisis_level", "none")
        if crisis_level and crisis_level != "none":
            crisis_key = f"crisis_{crisis_level}"
            counts[crisis_key] = counts.get(crisis_key, 0) + 1
    result["stance_counts"] = counts
    result["engine_version"] = "7.1"
    result["method"] = "V7.1 context-aware sentence and discourse heuristics; not validated NLP"
    result["validation_status"] = "UNVALIDATED — requires independent human-labelled real-world corpus"
    return result

# =============================================================================
# V9.1 CONTEXT / NEGATION / ATTRIBUTION REWORK
# =============================================================================
# Transparent deterministic heuristics. These rules are not a clinical risk
# assessment and are not a substitute for human annotation.

# Expand theme vocabulary while keeping grief/spirituality distinct from stigma.
THEME_TERMS.setdefault("Work / School", []).extend(["lecture", "classroom", "class", "campus", "seminar"])
THEME_TERMS.setdefault("Physical symptoms", []).extend([
    "heart would race", "heart raced", "heart racing", "my heart was racing",
    "hands would shake", "hands shook", "my hands were shaking", "couldn't breathe",
    "could not breathe", "shortness of breath", "felt like i was dying", "racing heart",
    "shaking hands", "trembling hands", "chest tightness", "tight chest"
])
THEME_TERMS.setdefault("Hope / Recovery", []).extend([
    "cured", "uncured", "still alive", "i am alive", "i'm alive", "alive", "survived",
    "keep going", "kept going", "rebuilding", "rebuild", "supportive", "supported"
])
THEME_TERMS["Grief / Loss"] = [
    "grief", "grieving", "bereavement", "bereaved", "mourning", "mourned", "mourn",
    "funeral", "burial", "memorial", "passed away", "died", "death", "loss", "lost him",
    "lost her", "lost my", "wound that would not close", "wound that won't close", "like a prayer",
    "after he died", "after she died", "after their death", "uncle died", "cousin died",
    "yas", "matem", "defn", "cenaze", "itki", "vefat", "olum", "yasini"
]
THEME_RX = {k: _build(v) for k, v in THEME_TERMS.items()}

# Explicit negation is local to each match. Intrinsic phrases such as "not wake
# up" remain crisis expressions; they are not treated as negated suicidal intent.
CRISIS_EVENT_RX = re.compile(
    r"\b(?:killed|kills|kill|murdered|took)\s+(?:himself|herself|themselves|his own life|her own life|their own life)\b|"
    r"\b(?:died by suicide|suicide death|suicide attempt|attempted suicide)\b", re.I)
CRISIS_AFFIRMATIVE_NEGATION_RX = re.compile(
    r"\b(?:not|never|no longer|isn't|is not|wasn't|was not|aren't|are not|am not|don't|do not|doesn't|does not)\s+"
    r"(?:currently\s+|right\s+now\s+|ever\s+)?(?:feel\s+|consider\s+myself\s+|think\s+i\s+am\s+)?"
    r"(?:suicidal|suicide|want\s+to\s+die|wanna\s+die|going\s+to\s+kill\s+myself|"
    r"plan\s+to\s+kill\s+myself|intend\s+to\s+die)\b", re.I)


def _crisis_match_negated(sentence: str, start: int, end: int, phrase: str) -> bool:
    before = sentence[max(0, start-90):start]
    after = sentence[end:min(len(sentence), end+45)]
    # "not because I want to die" negates this occurrence, not any earlier one.
    if re.search(r"\bnot\s+because\s+(?:i\s+)?$", before, re.I):
        return True
    if re.search(r"\b(?:not|never|no longer|isn't|is not|wasn't|was not|am not|aren't|are not|don't|do not|doesn't|does not)\s+(?:(?:really|currently|right now|feel|think|consider myself)\s+)?$", before, re.I):
        return True
    if re.search(r"\b(?:i|we)\s+(?:do not|don't|did not|didn't)\s+(?:think|believe|feel|consider)\s+(?:that\s+)?(?:i|we)\s+(?:am|are|was|were)\s+(?:currently\s+)?(?:suicidal|going to kill myself)\b", sentence, re.I):
        return True
    if re.search(r"\b(?:not|never)\s+(?:suicidal|suicide)\b", sentence[max(0,start-35):end+25], re.I):
        return True
    return False


def assess_crisis(text: str) -> Dict[str, Any]:
    """Context-aware text-framing screen. Negated matches go to review, not to 'safe'."""
    raw = str(text or "")
    matches: List[Dict[str, Any]] = []
    negated_reviews: List[Dict[str, Any]] = []
    for _, _, sentence in _sentence_spans(raw):
        fs = fold(sentence)
        if CRISIS_FALSE_RX.search(fs):
            fs = CRISIS_FALSE_RX.sub(" ", fs)
        quoted = bool(re.search(r'["“”‘’].*?["“”‘’]', sentence))
        reported = bool(re.search(
            r"\b(?:said|says|told|wrote|reported|according to|my (?:friend|brother|sister|cousin|uncle|aunt|father|mother)|"
            r"he said|she said|they said|my cousin|his friend|her brother)\b", fs)) or quoted
        informational = bool(CRISIS_INFO_RX.search(fs))
        toks = set(TOKEN_RE.findall(fs))
        first_person = bool(toks & FIRST_PERSON) or bool(re.search(
            r"\b(?:i|i'm|im|i've|i'd|i'll|me|my|myself|men|menim|ozum|ozumu|ozume)\b", fs))
        candidates = []
        for m in CRISIS_RX.finditer(fs):
            phrase = m.group(0)
            if _crisis_match_negated(fs, m.start(), m.end(), phrase):
                negated_reviews.append({
                    "phrase": phrase, "context": sentence[:300],
                    "source_type": "negated crisis-related wording",
                    "rule_id": "CRISIS_NEGATED_REVIEW_01",
                    "lexicon_version": CRISIS_RULESET_VERSION,
                    "tier": "negated_review"
                })
                continue
            candidates.append((m.start(), m.end(), phrase, "self_report" if first_person else "possible"))
        for m in CRISIS_EVENT_RX.finditer(fs):
            candidates.append((m.start(), m.end(), m.group(0), "third_party_event"))
        for start, end, phrase, kind in candidates:
            if kind == "third_party_event":
                level, source_type = "possible", "third-party / historical event"
            elif informational:
                level, source_type = "informational", "informational discussion"
            elif reported:
                level, source_type = "possible", "quoted / reported person"
            elif first_person:
                level, source_type = "first_person", "first-person textual disclosure"
            else:
                level, source_type = "possible", "unspecified subject"
            matches.append({"phrase": phrase, "level": level, "context": sentence[:300],
                            "quoted_or_reported": reported, "source_type": source_type,
                            "negated": False, "rule_id": "CRISIS_CONTEXT_V9_01",
                            "lexicon_version": CRISIS_RULESET_VERSION})
    order = {"first_person": 3, "possible": 2, "informational": 1}
    level = max((m["level"] for m in matches), key=lambda x: order[x]) if matches else "none"
    return {
        "flagged": bool(matches), "level": level, "matches": matches,
        "review_required": bool(negated_reviews),
        "review_tier": "negated_review" if negated_reviews else None,
        "negated_review_matches": negated_reviews,
        "notice": "Textual signal only; not a diagnosis, clinical risk assessment, or estimate of imminence. No flag does not mean no risk."
    }

# Stigma context: remove negated/affirmatively rejected labels from stigma hits.
V72_NEGATED_STIGMA_RX = re.compile(
    r"\b(?:you|i|we|they|he|she)\s+(?:are|am|is|was|were)\s+not\s+(?:crazy|weak|lazy|broken|ashamed)\b|"
    r"\b(?:you're|you aren't|i'm|we're|they're|he's|she's)\s+not\s+(?:crazy|weak|lazy|broken|ashamed)\b|"
    r"\bi\s+am\s+not\s+(?:ashamed|weak|crazy)\b|"
    r"\bnot\s+(?:a\s+)?(?:sign\s+of\s+)?weakness\b|"
    r"\b(?:not|never)\s+(?:a\s+)?moral\s+failure\b", re.I)
V72_SILENCE_CRITIQUE_RX = re.compile(
    r"\b(?:that\s+)?silence\s+(?:is\s+(?:not\s+neutral|violent)|kills?)\b|"
    r"\bthe\s+silence\s+that\s+(?:says?|tells?\s+you)\b", re.I)
V72_ANTI_RX = re.compile(
    r"\b(?:you|i|we|they)\s+(?:are|am|is)\s+not\s+(?:crazy|weak|alone|broken)\b|"
    r"\bi\s+am\s+not\s+ashamed\b|\b(?:silence\s+is\s+violent|silence\s+kills?)\b|"
    r"\bnot\s+because\s+i\s+want\s+to\s+die\b|\b(?:challenge|challenging|challenged)\s+stigma\b|"
    r"\b(?:stigma|silence|shame)\s+(?:causes?|creates?|produces?)\s+(?:harm|violence|barriers?)\b", re.I)
V72_NEGATION_PREFIX_RX = re.compile(r"\b(?:not|never|no longer|isn't|is not|wasn't|was not|am not)\s+$", re.I)


V9_ENACTED_STIGMA_RX = re.compile(
    r"\b(?:excluded|isolated|mocked|ridiculed|insulted|bullied|harassed|humiliated|"
    r"denied (?:me |them |him |her )?(?:access|service|treatment|a job|employment)|"
    r"refus(?:e|es|ed|ing).{0,45}(?:access|service|treatment)|"
    r"fired me|dismissed me|called me (?:weak|crazy|dangerous|lazy)|"
    r"treated me as (?:dangerous|less than|a burden)|"
    r"işdən çıxar|işə götürm|xidmətdən imtina|müalicədən imtina|girişə icazə vermə|"
    r"lağa qoy|təhqir et|kənarlaşdır|ayrı-seçkilik|diskriminasiya et)\b", re.I)
V9_CRITIQUE_RX = re.compile(
    r"\b(?:harmful|damaging|false|misleading|dehumanising|dehumanizing)\s+(?:stereotype|myth|assumption|claim)\b|"
    r"\b(?:stereotype|myth|assumption|claim)\b.{0,100}\b(?:harmful|damaging|false|misleading|dehumanising|dehumanizing)\b|"
    r"\b(?:challenge|challenging|challenged|criticise|criticize|criticising|criticizing|reject|rejected|debunk|debunked|counter)\w*.{0,90}\b(?:stigma|stereotype|myth|dangerousness|discrimination)\b", re.I)


def _v72_sentence_classify(sentence: str) -> Dict[str, Any]:
    f = fold(sentence)
    enacted_incident = bool(V9_ENACTED_STIGMA_RX.search(sentence))
    phrases = []
    for rx in (STIGMA_GENERIC_RX, STIGMA_SELF_RX):
        for m in rx.finditer(f):
            # A negated label is anti-stigma, not a stigma assertion.
            window = f[max(0, m.start()-35):m.end()]
            if V72_NEGATED_STIGMA_RX.search(f) and re.search(
                r"\b(?:not|never|no longer|isn't|is not|wasn't|was not|am not)\b", window, re.I):
                continue
            # Metaphorical violence directed at silence is critique, not a label for people.
            if m.group(0) == "violent" and V72_SILENCE_CRITIQUE_RX.search(f):
                continue
            phrases.append(m.group(0))
    if re.search(r"\bsign\s+of\s+weakness\b", f) and not re.search(r"\bnot\s+(?:a\s+)?(?:sign\s+of\s+)?weakness\b", f):
        phrases.append("sign of weakness")
    if enacted_incident:
        phrases.append("enacted discrimination / exclusion")
    phrases = sorted(set(phrases), key=len, reverse=True)
    compact = []
    for phrase in phrases:
        if not any(phrase in x or x in phrase for x in compact): compact.append(phrase)
    phrases = compact[:10]

    quoted = bool(V6_QUOTE_RX.search(sentence)) or bool(re.search(r'["“”‘’].*?["“”‘’]', sentence))
    reporting = bool(re.search(
        r"\b(?:my\s+(?:father|mother|parent|friend|brother|sister|relative|teacher|doctor|uncle|aunt|cousin)|"
        r"(?:he|she|they|someone|a\s+relative|one\s+relative|people|society|the\s+article|the\s+report))\b"
        r".{0,120}\b(?:said|says|told|claimed|believed|thought|called|suggested|argued|wrote|used\s+to\s+say)\b|"
        r"\b(?:she|he|they|my\s+\w+)\s+said\s*:", sentence, re.I))
    past_belief = bool(V71_PAST_BELIEF_RX.search(sentence))
    explicit_rejection = (bool(V72_NEGATED_STIGMA_RX.search(sentence)) or
                          bool(V72_SILENCE_CRITIQUE_RX.search(sentence)) or
                          bool(V9_CRITIQUE_RX.search(sentence)))
    current_self = bool(V71_SELF_BELIEF_RX.search(sentence)) and not explicit_rejection
    endorsement = bool(V6_ENDORSE_RX.search(sentence))

    if explicit_rejection:
        label, temporal = "rejected_stigma", "current rejection / anti-stigma"
        reason = "the stigma-related proposition is negated or the wording explicitly criticises stigma/silence"
    elif past_belief and phrases:
        label, temporal = "past_self_stigma_belief", "past belief"
        reason = "first-person past belief; current endorsement is not inferred"
    elif enacted_incident and phrases:
        label, temporal = "reported_stigma", "reported enacted incident"
        reason = "a concrete discriminatory act or exclusion is described; narrator endorsement is not inferred"
    elif reporting and phrases:
        label, temporal = "stigma_mentioned_context_unclear", "reported / attributed; stance unresolved"
        reason = "a stereotype is attributed or quoted, but no concrete enacted incident or clear narrator stance is established"
    elif endorsement and phrases:
        label, temporal = "potentially_endorsing_stigma", "current / unspecified"
        reason = "generalising stigma proposition; human review required"
    elif current_self and phrases:
        label, temporal = "possible_self_stigma", "current self-reference"
        reason = "possible first-person self-directed stigma; human review required"
    elif phrases:
        label, temporal = "stigma_mentioned_context_unclear", "uncertain"
        reason = "stigma-related wording present but source or stance is unresolved"
    else:
        label, temporal = "no_stigma_expression_detected", "not applicable"
        reason = "no non-negated stigma proposition detected in this sentence"

    if reporting or quoted:
        speaker = "reported / quoted source (identity inferred from text; verify manually)"
    elif re.search(r"\b(?:i|we|my|our)\b", f):
        speaker = "first-person narrator (identity not verified)"
    else:
        speaker = "narrative voice / unspecified source"
    anti = []
    if explicit_rejection: anti.append("explicit rejection / anti-stigma framing")
    anti.extend(m.group(0) for m in V72_ANTI_RX.finditer(sentence))
    anti = list(dict.fromkeys(anti))[:10]
    return {"label": label, "reason": reason, "speaker": speaker,
            "temporal_status": temporal, "reported_or_quoted": bool(reporting or quoted),
            "reversal_detected": False, "stigma_phrases": phrases,
            "anti_cues": anti, "endorsement_pattern": label == "potentially_endorsing_stigma"}


_v6_sentence_classify = _v72_sentence_classify

_BASE_ANALYZE_V72 = _analyze_story_text_v71
V72_FEAR_RX = re.compile(r"\b(?:i|we)\s+(?:was|were|am|are)\s+afraid\b|\bi\s+feared\b", re.I)
V72_FEAR_RESOLUTION_RX = re.compile(r"\b(?:i|we)\s+(?:am|are)\s+no\s+longer\s+afraid\b|\bi\s+don't\s+fear\b|\bi\s+am\s+not\s+afraid\s+anymore\b", re.I)
V72_DISCLOSURE_CHANGE_RX = re.compile(r"\b(?:admitted|acknowledged|confessed|opened\s+up|shared\s+that)\b", re.I)
V72_REJECT_CUE_RX = re.compile(r"\b(?:i|we)\s+(?:now\s+)?(?:disagree|do not agree|don't agree|no longer agree|reject|no longer believe|don't believe|do not believe|was wrong|were wrong|changed my mind)\b", re.I)


def analyze_story_text(text: str) -> Dict[str, Any]:
    raw = str(text or "")
    result = _BASE_ANALYZE_V72(raw)
    sentences = [x[2] for x in _sentence_spans(raw)]
    rows = result.get("sentence_stances", [])

    # Keep one sentence audit row per sentence, regardless of upstream output.
    by_sentence = {r.get("sentence", ""): r for r in rows}
    rebuilt = []
    for sentence in sentences:
        row = by_sentence.get(sentence[:400])
        if row is None:
            c = _v72_sentence_classify(sentence); cr = assess_crisis(sentence)
            row = {"sentence": sentence[:400], "stance": c["label"], "reason": c["reason"],
                   "speaker": c["speaker"], "temporal_status": c["temporal_status"],
                   "reported_or_quoted": c["reported_or_quoted"], "reversal_detected": False,
                   "crisis_level": cr["level"], "crisis_label": cr["level"],
                   "crisis_phrases": [m["phrase"] for m in cr["matches"]]}
        row.setdefault("source_type", "reported / quoted" if row.get("reported_or_quoted") else "narrator / narrative")
        row.setdefault("uncertainty", "heuristic; human review required")
        rebuilt.append(row)
    rows = rebuilt

    # Document-level discourse link: a narrator's later disagreement can
    # establish anti-stigma direction for a previously reported statement.
    discourse_rejection = False
    for i, sentence in enumerate(sentences):
        if _v72_sentence_classify(sentence)["label"] == "reported_stigma":
            if any(V72_REJECT_CUE_RX.search(later) for later in sentences[i+1:i+6]):
                discourse_rejection = True
                for row in rows:
                    if row["sentence"] == sentence[:400]:
                        row["reason"] += "; later narrator disagreement detected in document context"
                        row["temporal_status"] += " → later rejection cue"
    # Document-level belief change: only count an actual later change cue, not
    # merely remembering or repeating an earlier belief.
    reversals = []
    for i, sentence in enumerate(sentences):
        if V6_REVERSAL_RX.search(sentence):
            reversals.append({"prior_belief_sentence": sentence[:350], "change_evidence": sentence[:350],
                              "interpretation": "explicit within-sentence reversal; verify speaker and scope"})
            continue
        if V72_FEAR_RX.search(sentence):
            later = next((s for s in sentences[i+1:i+8] if V72_FEAR_RESOLUTION_RX.search(s)), None)
            if later:
                reversals.append({"prior_belief_sentence": sentence[:350], "change_evidence": later[:350],
                                  "interpretation": "fear / avoidance followed by explicit resolution; verify narrator continuity"})
                continue
        if V71_PAST_BELIEF_RX.search(sentence) and _v72_sentence_classify(sentence)["stigma_phrases"]:
            later = next((s for s in sentences[i+1:i+13]
                          if (V71_CHANGE_CUE_RX.search(s) or V71_REJECTION_RX.search(s))
                          and V71_STIGMA_TOPIC_RX.search(s)), None)
            if later:
                reversals.append({"prior_belief_sentence": sentence[:350], "change_evidence": later[:350],
                                  "interpretation": "past stigma belief followed by explicit change/rejection; verify narrator continuity"})
    for row in rows:
        for pair in reversals:
            if row["sentence"] == pair["prior_belief_sentence"]:
                row["reversal_detected"] = True
                row["reason"] = "linked to later explicit change statement; heuristic discourse link"
    result["sentence_stances"] = rows
    result["belief_reversals_detected"] = len(reversals)
    result["belief_reversal_evidence"] = reversals
    result["discourse_rejection_detected"] = discourse_rejection

    # Recompute stigma evidence from context-aware sentence labels; do not retain
    # anti-stigma/negated lexical hits from the earlier raw keyword pass.
    stigma_ev, anti_ev = [], []
    for row in rows:
        sentence = row["sentence"]
        c = _v72_sentence_classify(sentence)
        for phrase in c["stigma_phrases"]:
            stigma_ev.append({"phrase": phrase, "context": sentence, "stance": c["label"],
                              "speaker": c["speaker"], "temporal_status": c["temporal_status"]})
        for cue in c["anti_cues"]:
            anti_ev.append({"phrase": cue, "context": sentence, "speaker": c["speaker"]})
    result["stigma_evidence"] = stigma_ev[:40]
    result["anti_stigma_evidence"] = anti_ev[:40]
    labels = [r.get("stance") for r in rows]
    # Reconcile lexicon theme counts with context labels: rejected/negated
    # expressions belong in anti-stigma evidence, not in a raw stigma count.
    positive_stigma_n = sum(1 for x in stigma_ev if x["stance"] in {
        "reported_stigma", "past_self_stigma_belief", "potentially_endorsing_stigma", "possible_self_stigma"})
    unclear_stigma_n = sum(1 for x in stigma_ev if x["stance"] == "stigma_mentioned_context_unclear")
    if positive_stigma_n:
        result["themes"]["Stigma"] = positive_stigma_n
        result["theme_evidence"]["Stigma"] = [x["context"] for x in stigma_ev if x["stance"] in {
            "reported_stigma", "past_self_stigma_belief", "potentially_endorsing_stigma", "possible_self_stigma"}][:12]
    else:
        result["themes"].pop("Stigma", None)
        result["theme_evidence"].pop("Stigma", None)
    if unclear_stigma_n:
        result["themes"]["Stigma — context unclear"] = unclear_stigma_n
        result["theme_evidence"]["Stigma — context unclear"] = [x["context"] for x in stigma_ev if x["stance"] == "stigma_mentioned_context_unclear"][:12]
    else:
        result["themes"].pop("Stigma — context unclear", None)
        result["theme_evidence"].pop("Stigma — context unclear", None)
    if any(x["stance"] == "reported_stigma" for x in stigma_ev):
        result["themes"]["Reported stigma"] = sum(1 for x in stigma_ev if x["stance"] == "reported_stigma")
    else:
        result["themes"].pop("Reported / challenged stigma", None)
        result["themes"].pop("Reported stigma", None)
    endorsing = labels.count("potentially_endorsing_stigma")
    reported = labels.count("reported_stigma")
    rejected = labels.count("rejected_stigma")
    self_stigma = labels.count("possible_self_stigma")
    past = labels.count("past_self_stigma_belief")
    positive_stigma_labels = {"reported_stigma", "past_self_stigma_belief", "potentially_endorsing_stigma", "possible_self_stigma"}
    unclear_stigma_labels = {"stigma_mentioned_context_unclear"}
    if any(x in positive_stigma_labels for x in labels):
        result["stigma_status"] = "present"
        result["stigma_present"] = True
    elif any(x in unclear_stigma_labels for x in labels):
        result["stigma_status"] = "unclear"
        result["stigma_present"] = None
    else:
        result["stigma_status"] = "absent"
        result["stigma_present"] = False
    if endorsing and (rejected or reported):
        result["stigma_direction"] = "mixed cues — endorsement and critique/reporting; human review required"
        result["author_stance"] = "mixed / unresolved (heuristic)"
    elif endorsing:
        result["stigma_direction"] = "potentially endorsing stigma"
        result["author_stance"] = "potentially endorsing stigmatizing claims (heuristic)"
    elif rejected or anti_ev or reversals or discourse_rejection:
        result["stigma_direction"] = "critical / anti-stigma"
        result["author_stance"] = "critical of stigma / supportive of inclusion (heuristic)"
    elif self_stigma:
        result["stigma_direction"] = "possible self-directed stigma"
        result["author_stance"] = "possible self-directed stigma; human review required"
    elif reported or past:
        result["stigma_direction"] = "stigma reported / historical belief; current author stance not fully established"
        result["author_stance"] = "reported / historical stigma; current stance requires context review"
    elif any(x in unclear_stigma_labels for x in labels):
        result["stigma_direction"] = "context unresolved — human review required"
        result["author_stance"] = "quoted or mentioned stigma; endorsement not established"
    else:
        result["stigma_direction"] = "no explicit stigma cue detected"
        result["author_stance"] = "no clear stigma-related stance detected"

    # Theme enrichment and context-aware additions.
    if reversals:
        result["themes"]["Belief change / Reversal"] = len(reversals)
        result["theme_evidence"]["Belief change / Reversal"] = [
            f"Prior: {x['prior_belief_sentence']} | Change: {x['change_evidence']}" for x in reversals[:10]]
    if any(re.search(r"\b(?:funeral|grief|bereav|mourning|mourn|wound that would not close)\b", s, re.I) for s in sentences):
        result["themes"].setdefault("Grief / Loss", 1)
    if any(re.search(r"\b(?:a woman answered|someone answered|the operator answered|hotline)\b", s, re.I) for s in sentences):
        result["themes"]["Social support"] = result["themes"].get("Social support", 0) + 1
        result["theme_evidence"]["Social support"] = [s[:260] for s in sentences if re.search(r"\b(?:a woman answered|someone answered|the operator answered)\b", s, re.I)][:5]

    # Re-evaluate crisis at match-level, preserving an affirmed match while
    # removing only the locally negated occurrence.
    crisis = assess_crisis(raw)
    result["crisis_assessment"] = crisis
    result["crisis"] = crisis["flagged"]
    for row in rows:
        cr = assess_crisis(row["sentence"])
        row["crisis_level"] = cr["level"]
        row["crisis_label"] = cr["level"]
        row["crisis_phrases"] = [m["phrase"] for m in cr["matches"]]
    if crisis["flagged"]:
        result["themes"]["Crisis / Distress"] = len(crisis["matches"])
        result["theme_evidence"]["Crisis / Distress"] = [
            f"{m['phrase']} — {m['source_type']}: {m['context']}" for m in crisis["matches"][:12]]
        result["tone"] = "crisis-related content detected — sentiment withheld"
        result["tone_score"] = None
    else:
        result["themes"].pop("Crisis / Distress", None)
        result["theme_evidence"].pop("Crisis / Distress", None)

    result["stance_counts"] = {}
    for row in rows:
        k = row.get("stance", "unknown")
        result["stance_counts"][k] = result["stance_counts"].get(k, 0) + 1
    result["engine_version"] = APP_VERSION
    result["method"] = "V9.1 contextual, local-negation and source-aware deterministic heuristics; not validated NLP"
    result["validation_status"] = "UNVALIDATED — independent human-labelled real-world corpus required"
    return result


def run_engine_regression_tests() -> pd.DataFrame:
    """Deterministic software checks for V9.1; not empirical accuracy estimates."""
    rows = []
    cases = [
        ("negated crisis routed to review", "I am not suicidal right now. I am not in crisis.", lambda r: (not r["crisis"]) and r["crisis_assessment"].get("review_required", False)),
        ("affirmative ideation with do not", "I do not want to live anymore.", lambda r: r["crisis"] and r["crisis_assessment"]["level"] == "first_person"),
        ("match-level negation", "I want to die, not because I want to die, but because I want someone to hear me.", lambda r: len(r["crisis_assessment"]["matches"]) == 1),
        ("third-person suicide event", "Last year my cousin killed himself. He was twenty-four.", lambda r: r["crisis"] and r["crisis_assessment"]["level"] == "possible"),
        ("metaphorical silence critique", "That silence is violent. That silence kills.", lambda r: "critical of stigma" in r["author_stance"] and not r["stigma_evidence"]),
        ("negated stigma", "You are not crazy. You are not weak. I am not ashamed.", lambda r: not r["stigma_evidence"] and bool(r["anti_stigma_evidence"])),
        ("quoted negated stigma", "She said: 'You are not crazy. You are having a panic attack.'", lambda r: not r["stigma_evidence"] and any(x["reported_or_quoted"] for x in r["sentence_stances"])),
        ("fear reversal", "I was afraid you would think I was weak. I am not afraid anymore.", lambda r: r["belief_reversals_detected"] > 0),
        ("reported enacted exclusion is present", "My colleagues excluded me from the project after learning about my diagnosis.", lambda r: r.get("stigma_status") == "present"),
        ("quoted stereotype without stance remains unclear", "My uncle said people with depression are lazy.", lambda r: r.get("stigma_status") == "unclear"),
        ("critique of stereotype is absent", "The claim that people with schizophrenia are dangerous is a harmful stereotype.", lambda r: r.get("stigma_status") == "absent"),
        ("not cured recovery", "I am not cured. I am not perfect. But I am alive.", lambda r: r["themes"].get("Hope / Recovery", 0) > 0),
        ("lecture school theme", "I was in the middle of a lecture.", lambda r: r["themes"].get("Work / School", 0) > 0),
        ("grief language", "At his funeral, I whispered a prayer beside a wound that would not close.", lambda r: r["themes"].get("Grief / Loss", 0) > 0),
        ("physical symptoms", "My heart would race, my hands would shake, and I couldn't breathe.", lambda r: r["themes"].get("Physical symptoms", 0) >= 3),
        ("hotline support", "I called a hotline. A woman answered.", lambda r: r["themes"].get("Help-seeking", 0) > 0 and r["themes"].get("Social support", 0) > 0),
        ("full sentence audit", "I felt afraid. The room was quiet.", lambda r: len(r["sentence_stances"]) == r["n_sentences"]),
        ("PII name de-duplication", "My name is Alex. I am Alex.", lambda r: r["pii"].count("self-introduced name") == 1),
    ]
    for name, sample, check in cases:
        try:
            result = analyze_story_text(sample)
            passed = bool(check(result))
            detail = result.get("author_stance", result.get("crisis_assessment", {}).get("level", ""))
        except Exception as exc:
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        rows.append({"test_type": "V9.1 targeted regression", "text": sample,
                     "expected": name, "result": detail, "passed": passed})
    return pd.DataFrame(rows)

def render_story_builder() -> None:
    section_header(
        "INTERACTIVE · ANONYMOUS · SESSION-ONLY",
        "Write Your Story",
        "English and Azerbaijani exploratory analysis with speaker, quotation, temporal stance and context cues. Raw story text stays in session memory; the report is downloadable, not auto-saved.",
    )

    info_box(
        "<strong>Privacy:</strong> raw story text is held in session memory and is not written to a story file. "
        "It disappears when the session ends or you press Reset. The analysis report is offered as an optional download. "
        "<strong>How it works:</strong> write → analyze → inspect themes, stigma direction, stance and evidence."
    )
    danger_box(
        "<strong>⚠ Please do NOT include</strong> real names, phone numbers, emails, addresses, "
        "social handles, or other identifiable information."
    )

    draft = st.text_area(
        "Your story (English or Azerbaijani)",
        key="story_textarea", height=220, max_chars=5000,
        placeholder="Example: 'I never told my family. For them, it was just being moody...'",
    )

    pii_now = detect_pii(draft) if draft.strip() else []
    if pii_now:
        st.warning("Possible identifier detected: " + ", ".join(pii_now) +
                   ". Please remove it before analyzing or sharing.")
    if draft.strip():
        live_crisis = assess_crisis(draft)
        if live_crisis["level"] == "first_person":
            danger_box("<strong>First-person crisis-related language detected.</strong> This is a text signal, not a clinical risk assessment. If this describes how you feel now and you may be in immediate danger, contact emergency support.")
            crisis_notice()
        elif live_crisis["level"] == "possible":
            st.warning("Possible crisis-related language detected. Please review the context; quoted, fictional or historical wording can also trigger this screen.")
            crisis_notice()
        elif live_crisis["level"] == "informational":
            st.info("Informational or reported crisis-related content detected. This does not establish a current personal crisis.")

    if draft.strip():
        live = analyze_story_text(draft)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Words", live["n_words"])
        c2.metric("Unique words", live["n_unique"])
        c3.metric("Reading time", f"~{live['reading_seconds']}s")
        c4.metric("Tone", live["tone"])
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🔍 Analyze", type="primary", **STRETCH):
            if len(draft.strip()) < 30:
                st.warning("Please write at least 30 characters.")
            else:
                story_result = analyze_story_text(draft)
                st.session_state["last_story_analysis"] = story_result
                st.session_state["last_story_text"] = draft
    with col_b:
        st.button("🗑 Clear", on_click=clear_story, **STRETCH)

    analysis = st.session_state.get("last_story_analysis")
    if analysis is None:
        return

    st.divider()
    st.markdown("### 📊 Analysis result")
    crisis_info = analysis.get("crisis_assessment", {})
    if crisis_info.get("review_required"):
        st.warning("Low-priority human review required: negated crisis-related wording was detected. A negated phrase is not interpreted as proof of safety.")
        with st.expander("Inspect negated wording sent to review"):
            st.dataframe(pd.DataFrame(crisis_info.get("negated_review_matches", [])), hide_index=True, **STRETCH)
    if analysis.get("crisis"):
        level = analysis.get("crisis_assessment", {}).get("level", "possible")
        if level == "first_person":
            danger_box("<strong>First-person crisis-related language detected.</strong> The app cannot determine intent, immediacy or clinical risk from text alone.")
            crisis_notice()
        elif level == "possible":
            st.warning("Possible crisis-related content detected. Review whether it is quoted, fictional, historical or current.")
            crisis_notice()
        else:
            st.info("Informational / reported crisis-related content detected; no current personal crisis is inferred.")
        matches = analysis.get("crisis_assessment", {}).get("matches", [])
        if matches:
            with st.expander("Inspect crisis-language evidence", expanded=True):
                st.dataframe(pd.DataFrame(matches[:20]), hide_index=True, **STRETCH)
    info_box(
        "This is a <strong>transparent rule-based heuristic</strong>, not a validated NLP or clinical tool. "
        "V8 separates crisis, stigma, sentiment and stance, and adds speaker/source cues, quotation handling and belief-reversal patterns; it still cannot reliably resolve "
        "sarcasm, long-distance attribution, ambiguous pronouns, nested quotations or all Azerbaijani morphology. "
        "No real-world accuracy is established; independent human review is required."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", analysis["n_words"])
    c2.metric("Sentences", analysis["n_sentences"])
    c3.metric("Lexical tone", analysis["tone"],
              f"lexicon balance: {analysis['tone_score']:.1f}" if analysis.get("tone_score") is not None else "score withheld", delta_color="off")
    c4.metric("Themes detected", len(analysis["themes"]))

    st.markdown("#### Stigma and author stance")
    s1, s2 = st.columns(2)
    stigma_status = analysis.get("stigma_status", "unclear")
    stigma_display = {"present":"Present", "absent":"No explicit stigma expression", "unclear":"Unclear — human review"}.get(stigma_status, "Unclear — human review")
    s1.metric("Stigma status (heuristic)", stigma_display)
    s2.metric("Apparent author stance (heuristic)", analysis.get("author_stance", "Not assessed"))
    st.caption("Stigma presence describes language in the text; it does not mean the author endorses that language. Crisis/distress wording is coded separately and is not automatically treated as stigma or self-stigma.")
    info_box(f"<strong>Rule-based stigma interpretation:</strong> {esc(analysis.get('stigma_direction', 'Not assessed'))}")
    # XAI
    st.markdown("#### 🔬 XAI evidence trace")
    method_note(
        "V7 separates crisis language, detected wording, speaker/source and apparent stance. Reported or quoted language is not automatically attributed to the article author; explicit belief reversal is tracked separately. Theme matches remain lexical cues, not validated constructs."
    )
    if analysis["theme_evidence"]:
        for theme, ev in analysis["theme_evidence"].items():
            st.markdown(
                f'<div class="card-teal">'
                f'<span class="tag-teal">{esc(theme)}</span>'
                f'<span class="tag-amber">{analysis["themes"].get(theme, len(ev))} hit(s)</span>'
                f'<p style="margin-top:.5rem;font-family:\'Courier New\',monospace;'
                f'font-size:.85rem;">Matched keywords: <strong>{esc(", ".join(ev))}</strong></p>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.warning("No recognized themes. This does not mean your story is 'wrong' — "
                   "it simply does not match the keyword dictionary.")

    if analysis.get("stigma_evidence") or analysis.get("anti_stigma_evidence"):
        with st.expander("Inspect stigma and anti-stigma context evidence", expanded=True):
            for label, evidence in [
                ("Stigma-related expressions", analysis.get("stigma_evidence", [])),
                ("Critical / anti-stigma cues", analysis.get("anti_stigma_evidence", [])),
            ]:
                st.markdown(f"**{label}**")
                if evidence:
                    for item in evidence[:12]:
                        st.markdown(f"- {esc(item.get('phrase', ''))}: {esc(item.get('context', ''))}")
                else:
                    st.caption("No matching evidence found.")

    if analysis.get("sentence_stances"):
        with st.expander("Sentence-level source and stance audit", expanded=True):
            st.caption("Heuristic labels only. A reported/quoted source does not establish the real-world speaker or the author's intent.")
            audit_df = pd.DataFrame(analysis["sentence_stances"])
            preferred = [c for c in ["sentence", "speaker", "source_type", "stance", "reason", "temporal_status", "reported_or_quoted", "reversal_detected", "crisis_level", "crisis_phrases", "uncertainty"] if c in audit_df.columns]
            st.dataframe(audit_df[preferred], hide_index=True, **STRETCH)
            st.caption(f"Audit coverage: {len(audit_df)} of {analysis['n_sentences']} sentences. Neutral sentences are included, not silently omitted.")
            reversals = analysis.get("belief_reversals_detected", 0)
            st.metric("Explicit belief reversals detected", reversals)
            if reversals == 0:
                st.caption("No discourse-level belief change was detected by the current rules. A change may still be implied through context, contrast, or events; this is not evidence that no change occurred.")
            else:
                st.markdown("**Belief-change evidence**")
                st.dataframe(pd.DataFrame(analysis.get("belief_reversal_evidence", [])), hide_index=True, **STRETCH)
            st.warning(analysis.get("validation_status", "Unvalidated prototype"))

    if analysis["themes"]:
        theme_df = pd.DataFrame(
            [{"Theme": k, "Hits": v}
             for k, v in sorted(analysis["themes"].items(), key=lambda x: -x[1])]
        )
        fig = px.bar(theme_df, x="Hits", y="Theme", orientation="h", color="Hits",
                     color_continuous_scale=["#425061", "#8EB6B0", "#101D2C"], text="Hits")
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_plotly(fig, 340), **STRETCH)

    st.markdown("#### Lexical polarity cues")
    st.caption("Counts of words in a small transparent lexicon. This is not a validated measure of emotion or author intent.")
    pos, neg = analysis["positive_hits"], analysis["negative_hits"]
    tone_df = pd.DataFrame({
        "Tone": ["Positive words", "Negative words", "Other words"],
        "Words": [pos, neg, max(0, analysis["n_words"] - pos - neg)],
    })
    fig2 = px.pie(tone_df, names="Tone", values="Words", color="Tone", hole=0.55,
                  color_discrete_map={"Positive words": "#8EB6B0", "Negative words": "#C47D72",
                                       "Other words": "#425061"})
    fig2.update_traces(textposition="inside", textinfo="percent")
    st.plotly_chart(style_plotly(fig2, 340), **STRETCH)

    st.markdown("#### Reproducibility artifact")
    story_payload = {
        "analysis": {
            "tone": analysis["tone"],
            "tone_score": analysis["tone_score"],
            "tone_measure": analysis["tone_measure"],
            "themes": analysis["themes"],
            "stigma_present": analysis["stigma_present"],
            "stigma_status": analysis.get("stigma_status", "unclear"),
            "stigma_direction": analysis["stigma_direction"],
            "author_stance": analysis["author_stance"],
            "crisis_flag": analysis["crisis"],
            "method": analysis["method"],
        },
        "sha256_text_hash": analysis["sha256"],
        "raw_text_included": False,
        "notice": "Heuristic exploratory output; not a diagnosis or validated NLP result.",
        "app_version": APP_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    story_json = json.dumps(story_payload, indent=2, ensure_ascii=False)
    xai_box(
        f"<b>SHA-256 text hash:</b> {esc(analysis['sha256'])}<br>"
        f"<b>Raw story stored in report:</b> No<br>"
        f"<b>App version:</b> {esc(APP_VERSION)}<br>"
        f"<b>Generated:</b> {esc(story_payload['generated_at'])}"
    )
    st.download_button(
        "Download analysis report (JSON)",
        data=story_json,
        file_name="neurometric_story_analysis.json",
        mime="application/json",
        **STRETCH,
    )

    st.markdown("#### Related scientific sources")
    if analysis["themes"]:
        top_theme = max(analysis["themes"], key=analysis["themes"].get)
        for rid in RELATED_SOURCES.get(top_theme, [1, 3]):
            ref = next((r for r in EVIDENCE_MASTER if r.get("id") == f"legacy_library_{rid}"), None)
            if ref:
                status = str(ref.get("status", "U"))
                finding = ref.get("key_results", {})
                finding = finding.get("summary", "") if isinstance(finding, dict) else str(finding)
                limitation = ref.get("limitations") or "No limitation recorded; source review required."
                source_url = ref.get("source_url") or ref.get("url") or ""
                st.markdown(
                    f'<div class="card-teal">'
                    f'<div class="kicker">Evidence status: {esc(status)} · {esc(str(ref.get("design") or "Design not recorded"))}</div>'
                    f'<strong>{esc(str(ref.get("title") or ref.get("authors") or "Untitled source"))}</strong><br>'
                    f'<span style="color:#8EB6B0;font-size:.86rem;">'
                    f'{esc(str(ref.get("authors") or "Unknown authors"))} ({esc(str(ref.get("year") or "n.d."))})</span>'
                    f'<p style="margin-top:.6rem;">{esc(str(finding))}</p>'
                    f'<p><strong>Limitations:</strong> {esc(str(limitation))}</p>'
                    f'{f"<a href='{esc(str(source_url))}' target='_blank' rel='noopener noreferrer'>Open recorded source</a>" if source_url else "Source URL not recorded."}'
                    f'</div>', unsafe_allow_html=True)

    else:
        st.caption("Sources appear when at least one theme is detected.")

    st.markdown("#### Suggested resources")
    info_box(
        "If your story reflects distress you are currently experiencing, please consider reaching "
        "out to a licensed mental health professional in your country."
    )

    st.divider()
    st.markdown("### Share within this session?")
    info_box("Sharing is voluntary. Shared stories remain in this app session only and are cleared when the session ends or is reset.")
    pii_saved = detect_pii(st.session_state["last_story_text"])
    crisis_saved = analysis.get("crisis", False)
    if pii_saved:
        st.warning("Sharing is disabled while a possible " + ", ".join(pii_saved) + " is present.")
    if crisis_saved:
        crisis_info = analysis.get("crisis_assessment", {})
        crisis_matches = crisis_info.get("matches", [])
        phrases = list(dict.fromkeys(m.get("phrase", "") for m in crisis_matches if m.get("phrase")))
        st.warning("Sharing is disabled because crisis-related language was detected: " + ", ".join(repr(x) for x in phrases[:5]))
        st.caption("The restriction is precautionary and does not mean the app has assessed an individual's risk.")
    st.button(
        "✓ Share anonymously in this session",
        on_click=share_story,
        disabled=bool(pii_saved) or crisis_saved,
        **STRETCH,
    )


# =============================================================================
# 11. MODULE — SELF-REFLECTION PROFILE
# =============================================================================

def compute_quiz_results(answers: Dict[str, str]) -> Dict[str, float]:
    dims: Dict[str, List[int]] = {k: [] for k in QUIZ_DIMENSIONS}
    for item in QUIZ_ITEMS:
        v = QUIZ_VALUES[answers[item["id"]]]
        dims[item["dim"]].append(6 - v if item.get("reverse") else v)
    return {k: round((float(np.mean(v)) - 1) / 4 * 100, 1) for k, v in dims.items()}


def render_quiz() -> None:
    section_header("8 ITEMS · 2 MIN · ANONYMOUS", "Your Stigma Profile",
                   "This is not a clinical diagnosis. It is a self-reflection profile.")
    info_box(
        "<strong>Important:</strong> these 8 items are <em>not a validated instrument</em>. "
        "Higher score = more of that dimension."
    )

    answers: Dict[str, Optional[str]] = {}
    for item in QUIZ_ITEMS:
        st.markdown(
            f'<div class="card-teal" style="padding:1rem 1.2rem;">'
            f'<div style="font-size:1rem;">{esc(item["text"])}</div></div>',
            unsafe_allow_html=True,
        )
        if RADIO_SUPPORTS_NONE:
            options, default_idx = QUIZ_SCALE, None
        else:
            options, default_idx = [UNSELECTED] + QUIZ_SCALE, 0
        raw = st.radio("Answer", options, index=default_idx, key=f"quiz_{item['id']}",
                       label_visibility="collapsed", horizontal=True)
        answers[item["id"]] = None if (raw is None or raw == UNSELECTED) else raw

    st.divider()
    n_missing = sum(1 for v in answers.values() if v is None)
    if st.button("📊 Show My Results", type="primary", **STRETCH):
        if n_missing:
            st.warning(f"Please answer all questions ({n_missing} remaining).")
            st.session_state["quiz_completed"] = False
        else:
            st.session_state["quiz_completed"] = True

    if st.session_state["quiz_completed"] and not n_missing:
        norm = compute_quiz_results(answers)
        st.session_state["quiz_results"] = norm
        render_quiz_results(norm)


def render_quiz_results(norm: Dict[str, float]) -> None:
    st.markdown("### Your profile")
    st.caption("Higher score = higher on this dimension. No clinical meaning.")

    fig = go.Figure(go.Scatterpolar(
        r=list(norm.values()) + [list(norm.values())[0]],
        theta=[QUIZ_DIMENSIONS[d] for d in norm] + [QUIZ_DIMENSIONS[next(iter(norm))]],
        fill="toself", line=dict(color=BRAND["teal"], width=3),
        fillcolor="rgba(92,133,129,0.25)",
    ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                      showlegend=False, height=460, font_family="Inter",
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, **STRETCH)

    keys = list(QUIZ_DIMENSIONS)
    for row in (keys[:3], keys[3:]):
        for col, k in zip(st.columns(3), row):
            col.metric(QUIZ_DIMENSIONS[k], f"{norm[k]:.0f}")

    st.markdown("### What this might mean")
    insights = []
    if norm["disclosure"] > 60:
        insights.append("**High disclosure concern** — a common barrier to help-seeking (Gulliver et al., 2010).")
    if norm["family"] > 60:
        insights.append("**High family concern** — often reported in collectivist contexts.")
    if norm["social_distance"] > 60:
        insights.append("**Higher social distance** — contact-based approaches tend to reduce this.")
    if norm["help_attitude"] < 50:
        insights.append("**Less positive attitude toward professional help.**")
    if norm["literacy"] < 50:
        insights.append("**Lower self-rated literacy** — information alone does not reliably reduce stigma.")
    if norm["media_awareness"] > 60:
        insights.append("**High media awareness** — a marker of critical media literacy.")
    for ins in insights or ["Balanced profile. Explore other modules for more insight."]:
        st.markdown(f"- {ins}")

    st.divider()
    c1, c2 = st.columns(2)
    c1.button("✍️ Write your story now →", key="quiz_to_story", on_click=goto,
              args=("02 · Write Your Story",), **STRETCH)
    c2.button("📚 Explore the evidence library", key="quiz_to_evidence", on_click=goto,
              args=("08 · Evidence Library",), **STRETCH)


# =============================================================================
# 12. MODULE — MEDIA CODING GAME
# =============================================================================

def render_media_coding() -> None:
    section_header("8 ILLUSTRATIVE HEADLINES · CODING PRACTICE", "Media Coding Game",
                   "Practice the M01–M10 framework against an illustrative answer key.")
    info_box(
        "This is a learning exercise: your answers are compared with an illustrative answer key. "
        "It is not an intercoder-reliability study and does not estimate Krippendorff’s α."
    )
    with st.expander("📖 Codebook (M01–M10)", expanded=False):
        st.dataframe(pd.DataFrame(MEDIA_CODEBOOK), hide_index=True, **STRETCH)

    st.divider()
    idx = st.session_state["coding_index"]
    if idx >= len(CODING_HEADLINES):
        render_coding_results()
        return

    hl = CODING_HEADLINES[idx]
    st.progress(idx / len(CODING_HEADLINES),
                text=f"Headline {idx + 1} of {len(CODING_HEADLINES)}")
    st.markdown(
        f'<div class="card-amber">'
        f'<div class="kicker">HEADLINE {idx + 1} / {len(CODING_HEADLINES)} · {esc(hl["country"])}</div>'
        f'<div style="font-family:Cormorant Garamond,serif;font-size:1.5rem;margin-top:.6rem;'
        f'line-height:1.4;">{esc(hl["title"])}</div>'
        f'<div style="color:#8EB6B0;font-size:.82rem;margin-top:.5rem;">{esc(hl["source"])}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Which codes are present in this headline? Select any number (including none).")

    cols = st.columns(2)
    for i, item in enumerate(MEDIA_CODEBOOK):
        with cols[i % 2]:
            st.checkbox(f"{item['code']} — {item['name']}",
                        key=f"code_{idx}_{item['code']}", help=item["definition"])

    b1, b2, b3 = st.columns(3)
    b1.button("← Back", key="coding_back", on_click=coding_back,
              disabled=idx == 0, **STRETCH)
    b2.button("⏭ Skip", key="coding_skip", on_click=coding_skip, args=(idx,), **STRETCH)
    b3.button("✓ Save & Next", key="coding_save", type="primary",
              on_click=coding_save, args=(hl["id"], idx), **STRETCH)


def render_coding_results() -> None:
    st.session_state["coding_completed"] = True
    answers = st.session_state["coding_answers"]
    st.markdown("### Your results")

    if not answers:
        st.info("No headlines were coded (all skipped).")
        st.button("Restart", on_click=restart_coding)
        return

    codes = [m["code"] for m in MEDIA_CODEBOOK]
    rows = []
    for hl_id, sel in answers.items():
        gold = next(h["gold"] for h in CODING_HEADLINES if h["id"] == hl_id)
        for c in codes:
            rows.append({"headline": hl_id, "code": c, "your": sel[c], "gold": gold[c]})
    df = pd.DataFrame(rows)
    accuracy = (df["your"] == df["gold"]).mean() * 100
    c1, c2 = st.columns(2)
    c1.metric("Headlines coded", f"{len(answers)}", f"of {len(CODING_HEADLINES)}", delta_color="off")
    c2.metric("Answer-key match", f"{accuracy:.1f}%")
    st.caption("This percentage measures agreement with the app’s illustrative answer key only; it is not intercoder reliability.")

    st.markdown("### Per-headline breakdown")
    for hl_id in answers:
        hl = next(h for h in CODING_HEADLINES if h["id"] == hl_id)
        sel, gold = answers[hl_id], hl["gold"]
        matches = sum(1 for c in codes if sel[c] == gold[c])
        with st.expander(f"{hl['title'][:60]}… · {matches}/{len(codes)} "
                         f"({matches / len(codes) * 100:.0f}%)"):
            st.markdown(f"**Gold standard:** {', '.join(c for c in codes if gold[c]) or 'none'}")
            st.markdown(f"**Your selection:** {', '.join(c for c in codes if sel[c]) or 'none'}")
            misses = [c for c in codes if sel[c] != gold[c]]
            if misses:
                st.markdown(f"**Mismatched codes:** {', '.join(misses)}")
            st.info(f"**Explanation:** {hl['explanation']}")

    st.divider()
    c1, c2 = st.columns(2)
    c1.button("← Review last headline", key="coding_review", on_click=coding_back, **STRETCH)
    c2.button("🔄 Play again", key="coding_again", on_click=restart_coding, **STRETCH)


# =============================================================================
# 13. MODULE — STORY LIBRARY
# =============================================================================

def render_story_library() -> None:
    section_header("SESSION + COMPOSITE NARRATIVES", "Story Library",
                   "Stories shared in this session, and composite illustrative narratives.")

    user_stories = st.session_state["user_stories"]
    st.markdown(f"### Stories shared in this session ({len(user_stories)})")
    if not user_stories:
        info_box("No stories in this session yet. Write and share one from 'Write Your Story'.")
        st.button("✍️ Write a story →", key="lib_to_story", on_click=goto,
                  args=("02 · Write Your Story",))
    for i, story in enumerate(user_stories, 1):
        analysis = story.get("analysis", {})
        themes = analysis.get("themes", {})
        top = max(themes, key=themes.get) if themes else "—"
        st.markdown(
            f'<div class="story-card"><span class="tag-teal">Story {i}</span>'
            f'<span class="tag-amber">{esc(top)}</span>'
            f'<span class="tag-teal">Tone: {esc(analysis.get("tone", "—"))}</span>'
            f'<p style="margin-top:.8rem;line-height:1.7;">{esc(story["text"])}</p>'
            f'<div style="color:#8EB6B0;font-size:.8rem;margin-top:.6rem;">'
            f'{esc(story["timestamp"][:10])} · '
            f'SHA-256: <code>{esc(story.get("sha256", "—")[:12])}…</code></div></div>',
            unsafe_allow_html=True,
        )
        st.button("Remove", key=f"rm_story_{i}",
                  on_click=lambda j=i - 1: st.session_state["user_stories"].pop(j))

    st.divider()
    st.markdown("### Composite illustrative narratives")
    info_box("The stories below are <strong>composite</strong> — not the story of any real person.")
    for story in COMPOSITE_STORIES:
        st.markdown(
            f'<div class="story-card amber"><span class="tag-amber">{esc(story["label"])}</span>'
            f'<span class="tag-teal">{esc(story["theme"])}</span>'
            f'<h4 style="margin-top:.6rem;">{esc(story["title"])}</h4>'
            f'<p style="line-height:1.7;">{esc(story["text"])}</p></div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# 14. MODULE — INTERVENTION SIMULATOR
# =============================================================================

MATERIALS = {
    "Short documentary (5–8 min) — composite narrative":
        "*Visual narrative: a young person talks about the difficulty of finding psychological support at "
        "university. They fear their family's reaction, but with a friend's support they take the first step.*",
    "Podcast episode (24 min) — silence and disclosure":
        "*Audio: an episode on 'Why do we stay silent?' — two young people discuss stigma, family pressure, "
        "and their first experience reaching out.*",
    "Short video (60–100 s) — hope and help":
        "*Video (80 s): a young person speaks to the camera: 'Asking for help is courage.'*",
    "Neutral information (control) — facts only":
        "*Neutral information: statistics on prevalence, treatment options, and pathways to care. "
        "No emotional narrative.*",
}
INT_ITEMS = [
    ("q1", "1. Seeking psychological help is acceptable to me."),
    ("q2", "2. If I struggled, I would seek professional help."),
    ("q3", "3. I would not hesitate to work with someone who has a mental health condition."),
]
INT_LABELS = ["Help acceptance", "Help-seeking intention", "Social acceptance"]


def render_intervention_simulator() -> None:
    section_header("PRE / POST · ILLUSTRATIVE", "Intervention Simulator",
                   "Does a media intervention shift your own attitudes?")
    info_box("This simulator is <strong>not a scientific trial</strong>. A change may simply reflect "
             "re-answering the same items.")

    stage = st.session_state["intervention_stage"]
    steps = ["before", "material", "after", "result"]
    st.progress((steps.index(stage) + 1) / len(steps),
                text=f"Step {steps.index(stage) + 1} of {len(steps)}")

    if stage == "before":
        st.markdown("### Step 1 — Baseline (T0)")
        st.markdown("Rate each item (1 = strongly disagree, 7 = strongly agree):")
        vals = {k: st.slider(t, 1, 7, 4, key=f"int_{k}") for k, t in INT_ITEMS}
        if st.button("✓ Save T0 → Go to intervention", type="primary", **STRETCH):
            intervention_set("material", intervention_before=vals,
                             intervention_after=None, intervention_choice=None)
            st.rerun()

    elif stage == "material":
        st.markdown("### Step 2 — Media intervention")
        material = st.radio("Choose material", list(MATERIALS), key="int_material_choice")
        with st.container(border=True):
            st.markdown(f"#### ▶ {material}")
            st.markdown(MATERIALS[material])
            st.caption("Neutral control material." if "Neutral" in material
                       else "Composite narrative — not a real participant's story.")
        if st.button("✓ 'Watched' → Go to T1", type="primary", **STRETCH):
            intervention_set("after", intervention_choice=material)
            st.rerun()

    elif stage == "after":
        st.markdown("### Step 3 — Post-measurement (T1)")
        vals = {k: st.slider(t, 1, 7, 4, key=f"int_{k}_after") for k, t in INT_ITEMS}
        if st.button("✓ See my result", type="primary", **STRETCH):
            intervention_set("result", intervention_after=vals)
            st.rerun()

    else:
        before = st.session_state["intervention_before"]
        after = st.session_state["intervention_after"]
        material = st.session_state.get("intervention_choice") or "—"
        st.markdown("### Your result")
        info_box(f"Material: <strong>{esc(material)}</strong>. This is the result of one person (you).")

        bv = [before[k] for k, _ in INT_ITEMS]
        av = [after[k] for k, _ in INT_ITEMS]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="T0 (before)", x=INT_LABELS, y=bv, marker_color="#D6A56C"))
        fig.add_trace(go.Bar(name="T1 (after)", x=INT_LABELS, y=av, marker_color="#8EB6B0"))
        fig.update_layout(barmode="group", yaxis_title="Score (1–7)", yaxis_range=[0, 7.5])
        st.plotly_chart(style_plotly(fig, 380), **STRETCH)

        for col, label, b, a in zip(st.columns(3), INT_LABELS, bv, av):
            col.metric(label, f"{a}", f"{a - b:+d} change")

        total = sum(av) - sum(bv)
        (success_box if abs(total) >= 2 else info_box)(
            f"<strong>Simulation result:</strong> total change {total:+d}. "
            "Single-person simulation — significance cannot be computed."
        )

        # Group-level SYNTHETIC simulation
        st.divider()
        st.markdown("### 📊 Group-level view (SYNTHETIC)")
        synth_banner("Synthetic group simulation — not your data, not a real trial")
        is_control = "Neutral" in material or "control" in material.lower()
        rng = np.random.default_rng(SYNTHETIC_SEED)
        n_sim = 80
        t0_sim = rng.normal(4.5, 0.7, n_sim)
        if is_control:
            t1_sim = t0_sim - rng.normal(0.10, 0.50, n_sim)
        else:
            t1_sim = t0_sim - rng.normal(0.55, 0.55, n_sim)

        dz, dlo, dhi = paired_dz_ci(t1_sim - t0_sim)
        tt = paired_ttest(t0_sim, t1_sim)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Synthetic N", n_sim)
        c2.metric("Cohen's dz", fmt(dz), interpret_d(dz), delta_color="off")
        c3.metric("95% CI", f"[{fmt(dlo)}, {fmt(dhi)}]" if dlo is not None else "—")
        c4.metric("Paired t p-value", f"{tt['p']:.4f}" if tt.get("available") else "—")
        st.caption("⚠ Synthetic data. Reported to demonstrate the reporting format.")

        st.divider()
        if st.button("🔄 Try again", **STRETCH):
            for k in [k for k in st.session_state if str(k).startswith("int_")]:
                del st.session_state[k]
            intervention_set("before", intervention_before=None,
                             intervention_after=None, intervention_choice=None)
            st.rerun()


# =============================================================================
# 15. MODULE — GLOBAL PULSE
# =============================================================================

def render_global_pulse() -> None:
    section_header("SESSION AGGREGATE", "Global Pulse",
                   "Aggregate view of the data collected in this session.")

    user_stories = st.session_state["user_stories"]
    quiz_results = st.session_state.get("quiz_results") if st.session_state["quiz_completed"] else None
    coding_answers = st.session_state["coding_answers"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stories", len(user_stories))
    c2.metric("Profile", "✓" if quiz_results else "—")
    c3.metric("Coding", f"{len(coding_answers)}/{len(CODING_HEADLINES)}" if coding_answers else "—")
    c4.metric("Session start", st.session_state["session_start"].strftime("%H:%M"))

    st.divider()
    st.markdown("### Most common themes in session stories")
    all_themes: Dict[str, int] = {}
    for s in user_stories:
        for theme, count in s.get("analysis", {}).get("themes", {}).items():
            all_themes[theme] = all_themes.get(theme, 0) + count
    if all_themes:
        theme_df = pd.DataFrame(
            [{"Theme": k, "Hits": v} for k, v in sorted(all_themes.items(), key=lambda x: -x[1])])
        fig = px.bar(theme_df, x="Hits", y="Theme", orientation="h", color="Hits", text="Hits",
                     color_continuous_scale=["#425061", "#8EB6B0", "#101D2C"])
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_plotly(fig, 380), **STRETCH)
    else:
        info_box("No themes yet. Share a story from 'Write Your Story'.")

    st.divider()
    st.markdown("### Your profile")
    if quiz_results:
        quiz_df = pd.DataFrame(
            [{"Dimension": QUIZ_DIMENSIONS[k], "Score": v} for k, v in quiz_results.items()])
        fig2 = px.bar(quiz_df, x="Score", y="Dimension", orientation="h", color="Score", text="Score",
                      color_continuous_scale=["#425061", "#8EB6B0", "#101D2C"])
        fig2.update_traces(texttemplate="%{text:.0f}", textposition="outside")
        fig2.update_layout(coloraxis_showscale=False, xaxis_range=[0, 105],
                            yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_plotly(fig2, 340), **STRETCH)
    else:
        st.info("Profile not completed yet.")

    st.divider()
    st.markdown("### Coding performance")
    if coding_answers:
        agree = []
        for hl_id, sel in coding_answers.items():
            gold = next(h["gold"] for h in CODING_HEADLINES if h["id"] == hl_id)
            agree.append(sum(sel[c] == gold[c] for c in sel) / len(sel))
        st.metric("Mean cell agreement with gold standard", f"{np.mean(agree) * 100:.1f}%")
    else:
        st.info("Coding game not completed yet.")

    st.divider()
    st.markdown("### Download session metadata")
    if user_stories:
        export_df = pd.DataFrame([
            {"story_id": i + 1, "text_length": len(s["text"]), "n_words": s["analysis"]["n_words"],
             "tone": s["analysis"]["tone"], "n_themes": len(s["analysis"]["themes"]),
             "sha256": s.get("sha256", ""), "timestamp": s["timestamp"]}
            for i, s in enumerate(user_stories)
        ])
        st.dataframe(export_df, hide_index=True, **STRETCH)
        st.download_button("📥 Download story metadata (CSV)",
                            export_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name="session_stories_metadata.csv", mime="text/csv")
    else:
        st.caption("Nothing to export yet. Story text itself is never included in the export.")

    st.caption("Data on this page exists only in this session and is deleted when you close "
               "the page or press 'Reset session' in the sidebar.")


# =============================================================================
# 16. MODULE — RESEARCH LAB
# =============================================================================

def usable_numeric_columns(df: pd.DataFrame) -> List[str]:
    cols = []
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() >= 0.5 and s.nunique(dropna=True) > 1:
            cols.append(c)
    return cols


def paired_wide(df: pd.DataFrame, outcome: str, w0: str, w1: str) -> pd.DataFrame:
    d = df[["response_id", "survey_wave", "group", outcome]].copy()
    d[outcome] = pd.to_numeric(d[outcome], errors="coerce")
    d["survey_wave"] = d["survey_wave"].astype(str)
    d["group"] = d["group"].astype(str)
    wide = d.pivot_table(index=["response_id", "group"], columns="survey_wave",
                         values=outcome, aggfunc="mean").reset_index()
    if w0 not in wide.columns or w1 not in wide.columns:
        return pd.DataFrame()
    wide = wide.dropna(subset=[w0, w1])
    wide["change"] = wide[w1] - wide[w0]
    return wide


def render_research_lab() -> None:
    section_header("REAL PSYCHOMETRIC ANALYSIS", "Research Lab",
                   "Upload your own CSV, or use the synthetic demo, to run statistical analysis.")

    uploaded = st.file_uploader("Upload CSV (survey data)", type=["csv"], key="lab_csv")
    if uploaded is None:
        use_synth = st.checkbox("Use synthetic demo data", value=True, key="use_synth")
    else:
        use_synth = False

    if uploaded is not None:
        try:
            df = load_csv_bytes(uploaded.getvalue(), uploaded.name)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            return
        st.success(f"✓ {len(df)} rows × {df.shape[1]} columns loaded. "
                   f"SHA-256: {sha256_df(df)[:16]}…")
    elif use_synth:
        df = get_synthetic_survey_df()
        synth_banner("Synthetic demo data — 8 fictional respondents at T0 and T1")
    else:
        info_box("Upload a CSV or tick the synthetic demo option.")
        return

    with st.expander("Data preview"):
        st.dataframe(df.head(20), **STRETCH)

    numeric_cols = usable_numeric_columns(df)
    if not numeric_cols:
        st.warning("No usable numeric columns found.")
        return

    # Reliability
    st.divider()
    st.markdown("### Internal consistency: Cronbach's α")
    st.caption("McDonald's ω is intentionally not estimated in this prototype: a defensible factor model is required. Reliability coefficients do not establish validity.")
    c1, c2 = st.columns([2, 1])
    with c1:
        alpha_cols = st.multiselect("Select items (≥ 3 recommended)", numeric_cols,
                                     default=numeric_cols[:min(3, len(numeric_cols))])
    with c2:
        reverse = st.multiselect("Reverse-scored items", alpha_cols)
        smin = st.number_input("Scale min", 0, 9, 1)
        smax = st.number_input("Scale max", 2, 10, 7)

    if len(alpha_cols) >= 3:
        if smax <= smin:
            st.error(f"Scale max ({smax}) must be greater than scale min ({smin}).")
        else:
            alpha_df = df
            if "survey_wave" in df.columns and df["survey_wave"].nunique() > 1:
                wave_pick = st.selectbox("Wave for reliability",
                                          sorted(df["survey_wave"].astype(str).unique()),
                                          key="alpha_wave")
                alpha_df = df[df["survey_wave"].astype(str) == wave_pick]
            scored = apply_reverse_scoring(alpha_df[alpha_cols], reverse, int(smin), int(smax))
            alpha, a_lo, a_hi, n, k = cronbach_alpha_with_ci(scored)
            omega, o_lo, o_hi = omega_with_ci(scored)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cronbach's α", fmt(alpha, 4), interpret_alpha(alpha), delta_color="off")
            c2.metric("α 95% CI", f"[{fmt(a_lo)}, {fmt(a_hi)}]")
            c3.metric("McDonald's ω", "Not estimated")
            c4.metric("ω 95% CI", "Not available")
            st.caption(f"N = {n}, k = {k}. Interpret α cautiously, especially with small samples or multidimensional items.")
    elif len(alpha_cols) == 2:
        st.warning("With only 2 items, α is not very informative. Use ≥ 3 items of one scale.")

    # Between-group
    st.divider()
    st.markdown("### Group comparison — Cohen's d + 95% CI")
    if "group" not in df.columns:
        st.info("For group comparison the data need a `group` column.")
        return
    groups = sorted(df["group"].dropna().astype(str).unique())
    if len(groups) < 2:
        st.info("At least 2 groups are required.")
        return

    gdf = df
    has_wave = "survey_wave" in df.columns and df["survey_wave"].nunique() > 1
    if has_wave:
        waves = sorted(df["survey_wave"].astype(str).unique())
        wave_sel = st.selectbox("Wave", waves, index=len(waves) - 1, key="grp_wave",
                                 help="Comparing groups within ONE wave keeps observations independent.")
        gdf = df[df["survey_wave"].astype(str) == wave_sel]

    c1, c2, c3 = st.columns(3)
    g_a = c1.selectbox("Group A", groups, index=0)
    g_b = c2.selectbox("Group B", groups, index=1)
    outcome = c3.selectbox("Outcome variable", numeric_cols, key="grp_outcome")

    warn_if_cross_country(gdf, outcome)

    y = pd.to_numeric(gdf[outcome], errors="coerce")
    arr_a = y[gdf["group"].astype(str) == g_a].to_numpy(dtype=float)
    arr_b = y[gdf["group"].astype(str) == g_b].to_numpy(dtype=float)
    na, nb = int(np.sum(~np.isnan(arr_a))), int(np.sum(~np.isnan(arr_b)))
    d, lo, hi = cohens_d_ci(arr_a, arr_b)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"Mean ({g_a}), n={na}", fmt(np.nanmean(arr_a) if na else None))
    c2.metric(f"Mean ({g_b}), n={nb}", fmt(np.nanmean(arr_b) if nb else None))
    c3.metric("Cohen's d (A − B)", fmt(d), interpret_d(d), delta_color="off")
    c4.metric("95% CI", f"[{fmt(lo)}, {fmt(hi)}]" if lo is not None else "—")
    c5.metric("Total N", na + nb)

    welch, mw = welch_ttest(arr_a, arr_b), mann_whitney(arr_a, arr_b)
    if welch.get("available"):
        st.markdown(f"- **Welch's t:** t = {welch['t']}, p = {welch['p']}")
    if mw.get("available"):
        st.markdown(f"- **Mann–Whitney U:** U = {mw['U']}, p = {mw['p']}")
    if min(na, nb) < 20:
        st.warning("Small N: estimates are unstable and CIs are wide. Treat as a workflow demonstration.")

    # Paired
    if {"response_id", "survey_wave", "group"} <= set(df.columns) and has_wave:
        st.divider()
        st.markdown("### Pre → post change within respondents (paired)")
        waves = sorted(df["survey_wave"].astype(str).unique())
        c1, c2, c3 = st.columns(3)
        w0 = c1.selectbox("Baseline wave", waves, index=0, key="pair_w0")
        w1 = c2.selectbox("Follow-up wave", waves, index=len(waves) - 1, key="pair_w1")
        p_out = c3.selectbox("Outcome", numeric_cols, key="pair_outcome")

        if w0 == w1:
            st.info("Choose two different waves.")
        else:
            wide = paired_wide(df, p_out, w0, w1)
            if wide.empty:
                st.info("No respondents have both waves.")
            else:
                rows = []
                for g, sub in wide.groupby("group"):
                    dz, dlo, dhi = paired_dz_ci(sub["change"].to_numpy())
                    wx = wilcoxon_signed(sub["change"].to_numpy())
                    rows.append({"Group": g, "N pairs": len(sub),
                                 f"Mean {w0}": round(sub[w0].mean(), 3),
                                 f"Mean {w1}": round(sub[w1].mean(), 3),
                                 "Mean change": round(sub["change"].mean(), 3),
                                 "dz": dz,
                                 "95% CI": f"[{fmt(dlo)}, {fmt(dhi)}]" if dlo is not None else "—",
                                 "Wilcoxon p": wx.get("p", "—")})
                st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)

                means = wide.melt(id_vars=["response_id", "group"],
                                   value_vars=[w0, w1], var_name="wave", value_name="score")
                means = means.groupby(["group", "wave"], as_index=False)["score"].mean()
                fig = px.line(means, x="wave", y="score", color="group", markers=True)
                st.plotly_chart(style_plotly(fig, 340), **STRETCH)

                ca = wide.loc[wide["group"] == g_a, "change"].to_numpy(dtype=float)
                cb = wide.loc[wide["group"] == g_b, "change"].to_numpy(dtype=float)
                dd, dlo, dhi = cohens_d_ci(ca, cb)
                st.markdown(
                    f"**Difference in change, {g_a} vs {g_b}:** d = {fmt(dd)} "
                    f"[{fmt(dlo)}, {fmt(dhi)}] (n = {len(ca)} vs {len(cb)})."
                )

    st.caption("⚠ Effect sizes and 95% CIs are shown together on purpose. CIs use normal approximations.")


# =============================================================================
# 17. MODULE — EVIDENCE LIBRARY
# =============================================================================

def render_evidence_library() -> None:
    """Compatibility entry point; all displayed evidence comes from EVIDENCE_MASTER."""
    render_evidence_master_hub()


# =============================================================================
# 18. MODULE — MEDIA OBSERVATORY
# =============================================================================

def render_media_observatory() -> None:
    section_header("CROSS-CULTURAL", "Media Observatory",
                   "Explore how different countries frame mental health in media.")

    info_box(
        "All headlines are <strong>composite / illustrative</strong>. Real cross-country comparison "
        "requires systematic corpus collection and measurement invariance testing."
    )

    obs_rows = []
    for hl in CODING_HEADLINES:
        codes_active = [c for c, v in hl["gold"].items() if v == 1]
        obs_rows.append({
            "id": hl["id"], "country": hl.get("country", "—"),
            "headline": hl["title"], "codes_active": codes_active,
            "n_codes": len(codes_active),
            "has_stigma": any(c in codes_active for c in ["M01", "M02", "M03", "M04"]),
            "has_anti_stigma": any(c in codes_active for c in ["M05", "M06", "M07", "M10"]),
        })
    obs_df = pd.DataFrame(obs_rows)

    c1, c2 = st.columns(2)
    with c1:
        country_filter = st.multiselect("Country", sorted(obs_df["country"].unique()),
                                          default=sorted(obs_df["country"].unique()),
                                          key="obs_country")
    with c2:
        frame_filter = st.multiselect("Frame direction", ["Stigma", "Anti-stigma"],
                                       default=["Stigma", "Anti-stigma"], key="obs_frame")

    filtered = obs_df[obs_df["country"].isin(country_filter)]
    if "Stigma" not in frame_filter:
        filtered = filtered[~filtered["has_stigma"]]
    if "Anti-stigma" not in frame_filter:
        filtered = filtered[~filtered["has_anti_stigma"]]

    st.markdown(f"### Filtered observations ({len(filtered)})")
    for _, row in filtered.iterrows():
        cls = "card-amber" if row["has_stigma"] else "card-teal"
        st.markdown(
            f'<div class="{cls}">'
            f'<span class="tag-teal">{esc(row["country"])}</span>'
            f'<span class="tag-amber">{row["n_codes"]} codes</span>'
            f'<p style="margin-top:.5rem;font-style:italic;">{esc(row["headline"])}</p>'
            f'<p style="font-family:monospace;font-size:.82rem;color:#8EB6B0;">'
            f'Active codes: {esc(", ".join(row["codes_active"]) or "none")}</p></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### Cross-country comparison")
    pivot = obs_df.groupby("country").agg(
        n_headlines=("id", "count"),
        stigma_rate=("has_stigma", "mean"),
        anti_rate=("has_anti_stigma", "mean"),
    ).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Stigma frame rate", x=pivot["country"],
                         y=pivot["stigma_rate"], marker_color="#C47D72"))
    fig.add_trace(go.Bar(name="Anti-stigma frame rate", x=pivot["country"],
                         y=pivot["anti_rate"], marker_color="#8EB6B0"))
    fig.update_layout(barmode="group", yaxis_title="Proportion of headlines",
                      yaxis_range=[0, 1.05])
    st.plotly_chart(style_plotly(fig, 360), **STRETCH)

    st.markdown("#### Country table")
    st.dataframe(pivot.rename(columns={
        "country": "Country", "n_headlines": "Headlines",
        "stigma_rate": "Stigma rate", "anti_rate": "Anti-stigma rate"
    }), hide_index=True, **STRETCH)

    st.caption("⚠ N per country is tiny (2–3 headlines). This is a demonstration, not a real cross-cultural study.")


# =============================================================================
# 19. MODULE — VALIDATION PROTOCOL
# =============================================================================

def render_validation_protocol() -> None:
    section_header("ANSWER-KEY CHECK · NOT INTERCODER RELIABILITY",
                   "Validation Protocol",
                   "A single user's coding is compared with the platform's illustrative answer key.")

    info_box(
        "This module currently measures answer-key agreement only. It does not estimate "
        "Krippendorff's α or Cohen's κ because there are not two or more independent human coders. "
        "For a genuine reliability study, at least two trained coders must independently code the "
        "same sampled units using a documented codebook; disagreements should be adjudicated only "
        "after the independent ratings are preserved."
    )

    st.markdown("### Practice coding")
    answers = {}
    for hl in CODING_HEADLINES:
        st.markdown(f"**{hl['title']}**")
        cols = st.columns(2)
        sel = {}
        for i, item in enumerate(MEDIA_CODEBOOK):
            with cols[i % 2]:
                sel[item["code"]] = int(st.checkbox(
                    f"{item['code']} — {item['name']}",
                    key=f"val_{hl['id']}_{item['code']}"))
        answers[hl["id"]] = sel
        st.markdown("---")

    if st.button("📊 Compare with illustrative answer key", type="primary", **STRETCH):
        codes = [c["code"] for c in MEDIA_CODEBOOK]
        rows = []
        for hl_id, sel in answers.items():
            gold = next(h["gold"] for h in CODING_HEADLINES if h["id"] == hl_id)
            for c in codes:
                rows.append({"headline": hl_id, "code": c, "your": sel[c], "answer_key": gold[c]})

        df = pd.DataFrame(rows)
        accuracy = float((df["your"] == df["answer_key"]).mean() * 100)
        c1, c2 = st.columns(2)
        c1.metric("Illustrative headlines", len(answers))
        c2.metric("Answer-key match", f"{accuracy:.1f}%")

        st.markdown("### Confusion matrix (your answer × answer key)")
        st.dataframe(
            pd.crosstab(df["your"], df["answer_key"],
                        rownames=["Your coding"], colnames=["Answer key"]),
            **STRETCH
        )

        per_code = (
            df.assign(match=(df["your"] == df["answer_key"]).astype(int))
              .groupby("code")
              .agg(n=("match", "count"), agreement=("match", "mean"))
              .reset_index()
        )
        per_code["agreement_pct"] = (per_code["agreement"] * 100).round(1)
        fig = px.bar(per_code, x="code", y="agreement_pct",
                     color="agreement_pct",
                     color_continuous_scale=["#C47D72", "#D6A56C", "#8EB6B0"],
                     text="agreement_pct")
        fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False,
                          yaxis_title="Agreement with answer key (%)",
                          yaxis_range=[0, 115])
        st.plotly_chart(style_plotly(fig, 340), **STRETCH)

        payload = {
            "n_headlines": len(answers),
            "n_headline_code_decisions": int(len(df)),
            "answer_key_agreement_pct": round(accuracy, 2),
            "reliability_coefficient": None,
            "interpretation": "Practice agreement with an illustrative answer key; not intercoder reliability.",
        }
        raw_csv = df.to_csv(index=False)
        artifact = build_artifact_report("answer_key_practice", payload, raw_csv)
        xai_box(
            f"<b>SHA-256:</b> {esc(artifact['sha256_raw'])}<br>"
            f"<b>Generated:</b> {esc(artifact['generated_at'])}"
        )
        st.download_button(
            "Download practice comparison (JSON)",
            json.dumps(artifact, indent=2),
            file_name="answer_key_practice.json",
            mime="application/json",
        )

    method_note(
        "To estimate Krippendorff's α, collect independent ratings from multiple human coders "
        "for the same units, preserve missing ratings, specify the measurement level, and report "
        "the number of units and coders. Do not treat an answer key as an independent coder."
    )


# =============================================================================
# 20. MODULE — GLOBAL RESEARCH FRAMEWORK
# =============================================================================

def render_global_framework() -> None:
    section_header("METHODOLOGY · ADAPTATION · GOVERNANCE", "Global Research Framework",
                   "How a truly global study is designed — beyond one country, one language, one culture.")

    st.markdown("### Why a global study is not one-size-fits-all")
    info_box("Applying the same questionnaire in every country does not make results comparable. "
             "Cross-cultural comparison needs a two-level data model.")

    st.markdown("### Two-level data model")
    c1, c2 = st.columns(2)
    c1.markdown(
        '<div class="card-teal"><div class="kicker">LEVEL 1</div><h4>Global Core</h4>'
        '<p>Identical core questions, validated instruments, and methodology across countries. '
        'Comparison allowed only after measurement invariance has been tested.</p></div>',
        unsafe_allow_html=True)
    c2.markdown(
        '<div class="card-amber"><div class="kicker">LEVEL 2</div><h4>Local Context</h4>'
        '<p>Language, culture, help systems, and local social characteristics. Regional adaptations '
        'regional questionnaires can inform local themes but are not validated scales without local psychometric evidence.</p></div>',
        unsafe_allow_html=True)

    st.divider()
    st.markdown("### Validated instruments")
    st.dataframe(pd.DataFrame(INSTRUMENTS), hide_index=True, **STRETCH)

    st.markdown("### Adaptation protocol")
    steps = [
        ("Forward translation", "By a bilingual subject-matter expert."),
        ("Back-translation", "By an independent translator who has not seen the original."),
        ("Expert committee review", "Reconcile discrepancies; preserve conceptual meaning."),
        ("Cognitive interviews", "With 5–10 members of the target population."),
        ("Pilot testing", "With 30–50 participants to check clarity and acceptability."),
        ("Psychometric validation", "EFA/CFA and reliability estimates only after model assumptions are checked."),
        ("Measurement invariance", "Configural, metric, scalar invariance across cultural groups."),
        ("Comparison", "Only after invariance has been established."),
    ]
    for i, (t, desc) in enumerate(steps, 1):
        with st.expander(f"{i}. {t}"):
            st.write(desc)

    st.divider()
    st.markdown("### Power analysis (interactive)")
    power_basis = st.selectbox("Evidence-based planning preset",
        ["General stigma — lower CI bound 0.06", "Help-seeking intention — lower CI bound 0.07",
         "Help-seeking attitude — lower CI bound 0.09", "Custom effect size"],
        key="framework_power_basis")
    preset_d = {"General stigma — lower CI bound 0.06":0.06,
                "Help-seeking intention — lower CI bound 0.07":0.07,
                "Help-seeking attitude — lower CI bound 0.09":0.09}
    if power_basis != "Custom effect size":
        st.session_state["framework_d"] = preset_d[power_basis]
    info_box("Planning defaults use conservative lower confidence-bound values from the dossier: general stigma g≈0.06, help-seeking intention g≈0.07 and help-seeking attitude g≈0.09. These are approximate standardized-effect inputs for a normal-approximation, two-independent-arm calculation (two-sided α=.05); confirm with a specialist power tool and the planned design before preregistration.")
    c1, c2, c3 = st.columns(3)
    d = c1.slider("Planning effect size (standardized mean difference)", 0.04, 0.80, 0.06, 0.01, key="framework_d")
    power_target = c2.slider("Target power", 0.70, 0.95, 0.80, 0.01, key="framework_power")
    attrition = c3.slider("Attrition (to inflate N)", 0.0, 0.35, 0.15, 0.01, key="framework_attrition")

    n_arm = sample_size_two_arm(d, 0.05, power_target)
    n_raw = n_arm * 2
    n_infl = int(math.ceil(n_raw / (1 - attrition)))
    c1, c2, c3 = st.columns(3)
    c1.metric("Per arm", n_arm)
    c2.metric("Total (raw)", n_raw)
    c3.metric("Total (with attrition)", n_infl,
              f"+{int(attrition * 100)}% attrition", delta_color="off")

    ns = list(range(10, max(300, n_arm * 2), 10))
    fig = px.line(power_curve(d, ns), x="n_per_arm", y="power")
    fig.add_hline(y=power_target, line_dash="dash", line_color=BRAND["amber"],
                   annotation_text=f"Target power = {power_target:.2f}")
    fig.add_vline(x=n_arm, line_dash="dash", line_color=BRAND["teal"],
                   annotation_text=f"n = {n_arm}")
    fig.update_layout(xaxis_title="n per arm", yaxis_title="power", yaxis_range=[0, 1.02])
    st.plotly_chart(style_plotly(fig, 340), **STRETCH)
    st.caption("For definitive calculation use G*Power or R's pwr package.")


# =============================================================================
# 21. MODULE — ETHICS & METHODOLOGY
# =============================================================================

def render_ethics() -> None:
    section_header("ETHICS · METHODOLOGY · LIMITATIONS", "Ethics & Methodology",
                   "The platform's ethical principles, methodological framework, and limitations.")

    st.markdown("### What we do")
    success_box(
        "• Work with validated instruments (MHLS, RIBS, PSOSH, MHSAS, ISMI)<br>"
        "• Report N, effect size, and 95% CI<br>"
        "• Label all synthetic data as SYNTHETIC<br>"
        "• Distinguish preprints from review-level evidence<br>"
        "• Require consent, anonymity, and data minimization<br>"
        "• Show XAI evidence traces and SHA-256 artifacts<br>"
        "• Adapt instruments culturally before comparison"
    )
    st.markdown("### What we do NOT do")
    danger_box(
        "• No clinical diagnosis, no individual risk scores<br>"
        "• No fabricated indices<br>"
        "• No causal claims from cross-sectional correlations<br>"
        "• No 'intervention effect' claims without a control group<br>"
        "• No cross-cultural comparison without invariance testing"
    )

    st.divider()
    st.markdown("### Seven ethical principles")
    principles = [
        ("Voluntary participation", "No one is forced to participate."),
        ("Informed consent", "Purpose, procedures, risks, and rights are explained."),
        ("Anonymity", "Names, phones, emails, addresses are not collected."),
        ("Age 18+ scope", "The youth survey covers ages 18–29."),
        ("Data minimization", "Only data necessary to answer the research question."),
        ("Transparency", "Methodology, limitations, funding openly disclosed."),
        ("Security", "Sensitive data on encrypted servers with restricted access."),
    ]
    for i, (t, desc) in enumerate(principles, 1):
        st.markdown(f"**{i}. {t}** — {desc}")

    st.divider()
    st.markdown("### Limitations (pre-registered)")
    st.markdown(
        """
        1. Pilot sample sizes are small; early findings are descriptive only.
        2. Control arm is not matched on all covariates.
        3. Media sample is limited to defined outlets.
        4. A four-week follow-up captures only short-term change.
        5. Cross-cultural validity of instruments is documented but still evolving.
        6. Digital interventions show smaller effects on help-seeking than on knowledge.
        7. Storytelling effects are small in magnitude.
        8. The in-app story analysis uses transparent phrase rules for exploratory topic and stance cues; it is not validated NLP.
        """
    )

    st.divider()
    st.markdown(f"- Creator: **{AUTHOR_NAME}**\n"
                f"- Platform version: **{APP_VERSION}**\n"
                f"- Last updated: **{datetime.now().strftime('%d %b %Y')}**")
    st.caption(f"© 2026 {AUTHOR_NAME} · The Neurometric Gaze. For research and education. Not a clinical service.")



# =============================================================================
# 22. MODULE — EVIDENCE & LIVED EXPERIENCE
# =============================================================================

def render_evidence_lived_experience() -> None:
    section_header("REAL-WORLD EVIDENCE · PUBLISHED STUDIES · PUBLIC TESTIMONIES",
                   "Evidence & Lived Experience",
                   "Published research findings and links to real, voluntarily shared stories. This page does not invent participant data or reproduce personal narratives.")
    danger_box("<strong>Evidence boundary:</strong> published survey and trial findings below are study-level results, not results collected by this app. Personal stories are illustrative lived-experience material, not representative samples and not proof of treatment effectiveness.")

    st.markdown("### What empirical research currently supports")
    rows = [
        {"Evidence": "Youth anti-stigma interventions", "Sample / design": "97 randomized controlled trials; 43,852 young people", "Finding": "Meta-analysis found short-term improvements in stigma-related outcomes; social-contact interventions had stronger effects on stigma-related behaviours than education-only approaches.", "Limit": "Short-term outcomes; do not equate attitude change with actual help-seeking or durable behaviour change.", "Source": "Crockett et al. (2025)"},
        {"Evidence": "Narrative persuasion meta-analysis", "Sample / design": "40 articles; 46 effect sizes across stigmatized conditions", "Finding": "Narratives showed a small overall effect on stigma reduction; first-person perspective was reported as a moderator.", "Limit": "Not mental-health-only; effect is small and context-dependent.", "Source": "Zhuang & Guidry (2022)"},
        {"Evidence": "Lived-experience vs actor video", "Sample / design": "N=1,216; randomized video intervention", "Finding": "Randomized comparison, N=1,216 (ages 18–30); do not claim lived-experience speaker superiority or equivalence without verified full-text results.", "Limit": "Brief, immediate outcomes; not proof of long-term behavioural change.", "Source": "Amsalem et al. (2023)"},
        {"Evidence": "This Is My Brave storytelling RCT", "Sample / design": "Randomized comparison; sample size not confirmed in the dossier", "Finding": "This Is My Brave videos and the comparison video both reduced desired social distance more than control.", "Limit": "One programme and sample; avoid broad generalization.", "Source": "Kosyluk et al. (2021)"},
        {"Evidence": "Mental Health Literacy Scale", "Sample / design": "Systematic review of 16 validation studies", "Finding": "15 of 15 studies reporting internal consistency were rated very good or adequate; reported alpha values ranged .72–.89.", "Limit": "Language versions and factor structures vary; translation alone does not establish measurement equivalence.", "Source": "ElKhalil et al. (2024)"},
        {"Evidence": "Mental Help Seeking Attitudes Scale", "Sample / design": "Scale development; Study 1 N=857 US adults", "Finding": "Nine-item measure evaluated with EFA, CFA and item-response methods; test-retest work was also reported.", "Limit": "A validated English instrument is not automatically validated in Azerbaijani or other populations.", "Source": "Hammer et al. (2018)"},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=430)
    st.caption("These figures are taken from the cited studies/reviews. They are not pooled or re-analysed by this app.")

    st.markdown("### Real, publicly shared lived-experience stories")
    story_sources = [
        ("This Is My Brave — Stories", "First-person stories and performances shared by people with lived experience; includes depression, anxiety, bipolar disorder, psychosis and other experiences.", "https://thisismybrave.org/stories/"),
        ("This Is My Brave — Evidence", "The organization’s research page links its programme evaluations and the randomized controlled trial; useful for separating testimony from measured audience outcomes.", "https://www.thisismybrave.com/evidence"),
        ("Make It OK — Lived experiences", "Stories from people living with mental illness, family members and caregivers; use as qualitative examples, not a representative sample.", "https://makeitok.org/stories/"),
        ("WHO Europe — Michael Ryan’s recovery story", "A WHO-published first-person recovery account, contextualized by the organization as a lived-experience feature.", "https://www.who.int/europe/news-room/feature-stories/item/a-catalyst-for-mental-health-recovery--the-power-of-lived-experience"),
    ]
    for title, description, url in story_sources:
        st.markdown(f"**[{title}]({url})**  \n{description}")
    info_box("Ethical use: link to the original publisher rather than copying full stories into this app. Do not scrape, re-identify, diagnose, or treat a public testimony as consent for unrelated research. For a new study, obtain ethics review and informed consent, allow withdrawal, minimize identifiers, and co-design with people with lived experience.")

    st.markdown("### Research references")
    references = [
        ("Crockett et al. (2025) — Interventions to Reduce Mental Health Stigma in Young People", "https://scispace.com/papers/interventions-to-reduce-mental-health-stigma-in-young-people-403709mde4bc"),
        ("Zhuang & Guidry (2022) — Does Storytelling Reduce Stigma?", "https://scispace.com/papers/does-storytelling-reduce-stigma-a-meta-analytic-view-of-1yzezd46"),
        ("Amsalem et al. (2023) — Stigma Reduction Via Brief Video Interventions", "https://scispace.com/papers/stigma-reduction-via-brief-video-interventions-comparing-2h8eeg0hta"),
        ("Kosyluk et al. (2021) — This Is My Brave randomized controlled trial", "https://scispace.com/papers/challenging-the-stigma-of-mental-illness-through-creative-2uhrno7w4o"),
        ("ElKhalil et al. (2024) — MHLS measurement properties systematic review", "https://scispace.com/papers/measurement-properties-of-the-mental-health-literacy-scale-2qm81x7091hj"),
        ("Hammer et al. (2018) — MHSAS development and validation", "https://scispace.com/papers/mental-help-seeking-attitudes-scale-mhsas-development-5gmwe6p1r3"),
        ("Tudehope et al. (2024) — Systematic review of social-media mental-health representation methods", "https://scispace.com/papers/what-methods-are-used-to-examine-representation-of-mental-4qxth85etk"),
        ("Baes et al. (2026) — Automatic Evaluation of Mental Health Stigma in Online Communication", "https://scispace.com/papers/automatic-evaluation-of-mental-health-stigma-in-online-3wttx1jfb122"),
        ("Ford et al. (2021) — Ethical framework for social-media text mining in health research", "https://scispace.com/papers/toward-an-ethical-framework-for-the-text-mining-of-social-3vhn7bnb33"),
        ("Wrzosek et al. (2026) — Crisis detection in mental-health chatbots: safety evidence review", "https://scispace.com/papers/suicide-and-crisis-risk-detection-in-mental-health-chatbots-ttylutri5up5"),
    ]
    for title, url in references:
        st.markdown(f"- [{title}]({url})")

    st.markdown("### Built-in software regression checks")
    st.caption("These hand-written checks verify expected rule behavior on a small set of known examples. They are not a representative test corpus, human annotation, clinical validation, or an accuracy estimate.")
    if st.button("Run crisis and belief-reversal regression tests", key="run_v7_regression"):
        test_df = run_engine_regression_tests()
        passed = int(test_df["passed"].sum())
        total = len(test_df)
        c1, c2, c3 = st.columns(3)
        c1.metric("Checks passed", f"{passed}/{total}")
        c2.metric("Checks failed", total - passed)
        c3.metric("Evidence status", "Software tests only")
        st.dataframe(test_df, hide_index=True, use_container_width=True)
        if passed == total:
            st.success("All deterministic regression checks passed. This does not establish real-world accuracy.")
        else:
            st.error("Some deterministic regression checks failed. Review the examples before deployment.")

    st.markdown("### Project quality gates — targets, not achieved results")
    gates = [
        {"Gate": "Independent human annotation", "Target": "At least 2 trained coders; documented codebook; blind independent coding", "Current status": "Not completed"},
        {"Gate": "Inter-coder reliability", "Target": "Krippendorff’s α / Cohen’s κ ≥ .80 as a project target; report CI and category-level results", "Current status": "Not measured"},
        {"Gate": "Locked external NLP test", "Target": "Macro-F1 ≥ .80 with per-class precision/recall, confusion matrix, 95% CI and source-level holdout", "Current status": "No independent labelled corpus"},
        {"Gate": "Crisis-language audit", "Target": "Separate false-negative review, context/negation/quotation tests, human escalation protocol; no clinical risk claims", "Current status": "Rule regression checks only"},
        {"Gate": "Survey measurement", "Target": "Validated instrument, translation/cognitive interviews, reliability and construct validity in target sample", "Current status": "No project survey collected"},
        {"Gate": "Audience-effect evidence", "Target": "Preregistered randomized comparison, power analysis, baseline/follow-up and ethical approval", "Current status": "No intervention trial conducted"},
        {"Gate": "Cross-cultural comparison", "Target": "Configural/metric/scalar invariance or justified partial invariance before comparing means", "Current status": "Not tested"},
        {"Gate": "Lived-experience governance", "Target": "Paid/advisory co-design, consent, withdrawal and interpretation review", "Current status": "Not yet established"},
    ]
    st.dataframe(pd.DataFrame(gates), hide_index=True, use_container_width=True)
    st.caption("The numerical targets are pre-specified project goals, not universal scientific laws. A threshold cannot substitute for transparent sampling, uncertainty, external replication or ethical review.")

    st.markdown("### What this means for this prototype")
    st.markdown("""
    - Keep **crisis language**, **stigma**, **anti-stigma framing**, **speaker attribution**, **tone**, and **help-seeking** as separate constructs.
    - Use human-coded media content as the gold standard; automated labels are a screening aid, not a substitute for coders.
    - Use validated scales only after translation, cognitive interviews, pilot testing, and psychometric evaluation in the target language and population.
    - Report attitudes, intentions, and actual help-seeking separately. A post-video survey cannot establish long-term behaviour change.
    - Include lived-experience advisors in codebook design and interpretation; published benchmark research has noted the risk of missing stigma forms without their input.
    """)




# =============================================================================
# 22A. RESEARCH-GRADE VALIDATION LAYER (v9.3)
# =============================================================================

STIGMA_TAXONOMY = {
    "mode": ["expressed_or_enacted", "perceived_or_experienced", "both", "unclear"],
    "domain": ["public", "structural", "associative", "self", "none", "unclear"],
    "public_subfactor": ["cognitive", "affective", "behavioural", "not_applicable"],
    "components": [
        "dangerousness", "personal_responsibility_or_blame", "uncontrollable",
        "controllable", "moral_or_character_flaw", "pity_or_condescension",
        "trivialisation", "immutability", "segregation_endorsement", "coercion",
        "contamination", "incompetence", "fear", "anger", "disgust",
        "ambivalence", "social_distancing", "bullying_or_mocking"
    ],
}
ANNOTATION_SCHEMA_VERSION = "1.0.0"

STIGMA_CONTEXT_REGRESSION_CASES = [
    {"case":"Critique of stigma","text":"The claim that people with schizophrenia are dangerous is a harmful stereotype.",
     "expected_annotation":"stigma_absent; critique/anti-stigma context","reason":"Discussing or criticising stigma is not automatically endorsing it."},
    {"case":"Reported enacted stigma","text":"My supervisor called me weak because I sought therapy.",
     "expected_annotation":"stigma_present; reported/enacted; context reviewed","reason":"Describes an incident of stigma by another actor."},
    {"case":"Clinical/risk framing","text":"The article discusses suicide prevention and clinical warning signs.",
     "expected_annotation":"Do not auto-label stigma","reason":"Risk/clinical language alone is not stigma."},
    {"case":"Sentiment mismatch","text":"The advocacy group condemns exclusion and asks for equal access.",
     "expected_annotation":"Stigma and sentiment coded separately","reason":"Sentiment is not a proxy for stigma."},
    {"case":"Structural exclusion","text":"The clinic refuses reasonable access to people with psychosocial disabilities.",
     "expected_annotation":"Review for structural stigma","reason":"Structural exclusion may not contain obvious negative sentiment."},
    {"case":"Self-directed shame in hopeful text","text":"I am hopeful now, but I still feel ashamed of my diagnosis.",
     "expected_annotation":"Review for self-stigma despite positive tone","reason":"Hopeful tone does not cancel self-directed shame."},
    {"case":"Trivialisation","text":"ADHD is just an excuse.",
     "expected_annotation":"Review for trivialisation / blame","reason":"A short phrase can express stigma without toxicity."},
]

CRISIS_RULESET_VERSION = "9.1.0"

EVIDENCE_DOSSIER = [
    {"id":"crockett_2025","authors":"Crockett et al.","year":2025,
     "journal":"JAMA Network Open","doi":"10.1001/jamanetworkopen.2024.54730",
     "url":"https://doi.org/10.1001/jamanetworkopen.2024.54730",
     "design":"Systematic review and three-level meta-analysis",
     "n":"97 studies; 43,852 people aged 10–24; pooled analyses used 74 studies",
     "key_results":{"knowledge":"Hedges g=0.66 (95% CI 0.43–0.89)",
                    "attitudes":"g=0.38 (0.20–0.56)","behaviours":"g=0.29 (0.13–0.45)",
                    "general_stigma":"g=0.20 (0.06–0.34)",
                    "help_seeking_attitudes":"g=0.18 (0.09–0.28)",
                    "help_seeking_intentions":"g=0.14 (0.07–0.21)"},
     "limitations":"Short-term outcomes; long-term follow-up needed. Included-study count differs from pooled-model count.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1001/jamanetworkopen.2024.54730"},
    {"id":"zhuang_guidry_2022","authors":"Zhuang & Guidry","year":2022,
     "journal":"Basic and Applied Social Psychology","doi":"10.1080/01973533.2022.2039657",
     "url":"https://doi.org/10.1080/01973533.2022.2039657",
     "design":"Meta-analysis","n":"46 effect sizes from 40 articles",
     "key_results":{"overall":"Small overall narrative-persuasion effect; first-person narratives more effective in reported analysis."},
     "limitations":"Broader stigma literature; not a mental-health-only pooled estimate.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1080/01973533.2022.2039657"},
    {"id":"baes_2026","authors":"Baes et al.","year":2026,
     "journal":"AACL-IJCNLP","doi":None,
     "url":"https://aclanthology.org/2026.aacl-long.120/",
     "design":"Human-annotated benchmark and model evaluation",
     "n":"470 targeted passages; not a prevalence sample",
     "key_results":{"agreement":"Stigma-presence exact agreement .66; Gwet AC1 .40. Model F1 varied; in-domain performance did not transfer reliably."},
     "limitations":"Targeted corpus; modest human agreement; not an Azerbaijani benchmark.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://aclanthology.org/2026.aacl-long.120/"},
    {"id":"jilka_2022","authors":"Jilka et al.","year":2022,
     "journal":"npj Schizophrenia","doi":"10.1038/s41537-021-00197-6",
     "url":"https://doi.org/10.1038/s41537-021-00197-6",
     "design":"Service-user annotated social-media text classification","n":"746 tweets",
     "key_results":{"model_selection":"Service-user input informed which error type to prioritize."},
     "limitations":"Domain-specific data; local external validation is required.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1038/s41537-021-00197-6"},
    {"id":"putnick_bornstein_2016","authors":"Putnick & Bornstein","year":2016,
     "journal":"Developmental Review","doi":"10.1016/j.dr.2016.06.004",
     "url":"https://doi.org/10.1016/j.dr.2016.06.004",
     "design":"Methodological review","n":"126 articles; 269 invariance tests",
     "key_results":{"invariance":"Assess measurement invariance before comparing latent means across groups."},
     "limitations":"Does not validate any instrument in Azerbaijani.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1016/j.dr.2016.06.004"},
    {"id":"rasulov_2018","authors":"Rasulov","year":2018,
     "journal":"Kazan Medical Journal","doi":"10.17816/KMJ2018-131",
     "url":"https://pubmed.ncbi.nlm.nih.gov/29927414/",
     "design":"Cross-sectional regional questionnaire study","n":"996 complete questionnaires",
     "key_results":{"themes":"Social distance, perceived social threat and tolerant attitude."},
     "limitations":"Nine ad hoc items, not a validated scale; thematic guidance only.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://pubmed.ncbi.nlm.nih.gov/29927414/"},
    {"id":"munir_2022","authors":"Munir et al.","year":2022,
     "journal":"Psychiatry Research","doi":"10.1016/j.psychres.2022.114409",
     "url":"https://doi.org/10.1016/j.psychres.2022.114409",
     "design":"Cross-national RIBS study of medical students",
     "n":"Azerbaijan 512; Kazakhstan 450; Turkey 268; North Macedonia 257; Poland 317",
     "key_results":{"finding":"Social-distance behaviour did not improve with advancing grade."},
     "limitations":"Medical-student sample and uneven sex ratios; cross-country comparisons need invariance testing.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1016/j.psychres.2022.114409"},
    {"id":"niederkrotenthaler_2022","authors":"Niederkrotenthaler et al.","year":2022,
     "journal":"The Lancet Public Health","doi":"10.1016/S2468-2667(21)00274-7",
     "url":"https://doi.org/10.1016/S2468-2667(21)00274-7",
     "design":"Systematic review and meta-analysis of hope/recovery stories",
     "n":"Six RCTs",
     "key_results":{"suicidal_ideation":"Pooled SMD −0.22 (95% CI −0.39 to −0.04); I²=5%.",
                    "help_seeking":"SMD 0.14 (−0.15 to 0.43), four studies; not statistically significant."},
     "limitations":"Primary analysis restricted to participants with some vulnerability; help-seeking evidence insufficient.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1016/S2468-2667(21)00274-7"},
    {"id":"niederkrotenthaler_2020","authors":"Niederkrotenthaler et al.","year":2020,
     "journal":"BMJ","doi":None,"url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC7190013/",
     "design":"Systematic review and meta-analysis of suicide reporting",
     "n":"Not imported from dossier",
     "key_results":{"finding":"Existence and source identified; effect sizes not read into this app."},
     "limitations":"No effect size displayed until primary paper is checked.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC7190013/"},
    {"id":"niederkrotenthaler_2010","authors":"Niederkrotenthaler et al.","year":2010,
     "journal":"The British Journal of Psychiatry","doi":None,
     "url":"https://www.cambridge.org/core/journals/the-british-journal-of-psychiatry/article/role-of-media-reports-in-completed-and-prevented-suicide-werther-v-papageno-effects/DFF62CAE7A44147EE9CAB4DFB50B49F0",
     "design":"Ecological media-content study",
     "n":"497 Austrian print reports, January–June 2005",
     "key_results":{"finding":"Repetitive reporting and suicide myths were associated with higher suicide rates; ecological association, not individual causal proof."},
     "limitations":"Ecological design; avoid causal interpretation.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://www.cambridge.org/core/journals/the-british-journal-of-psychiatry/article/role-of-media-reports-in-completed-and-prevented-suicide-werther-v-papageno-effects/DFF62CAE7A44147EE9CAB4DFB50B49F0"},
    {"id":"amsalem_selfie_2023","authors":"Amsalem et al.","year":2023,
     "journal":"Psychiatric Services","doi":"10.1176/appi.ps.20220168",
     "url":"https://pubmed.ncbi.nlm.nih.gov/36254455/",
     "design":"Two randomized controlled trials",
     "n":"895 young adults; 637 adolescents",
     "key_results":{"effect_size":"Reported Cohen d ranges 0.31–0.76 and 0.13–0.47 are within-group changes, not between-group effects."},
     "limitations":"Do not describe within-group change as treatment-vs-control effect.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://pubmed.ncbi.nlm.nih.gov/36254455/"},
    {"id":"kosyluk_storytelling","authors":"Kosyluk et al.","year":2021,
     "journal":"Community Mental Health Journal","doi":"10.1007/s10597-020-00625-4",
     "url":"https://doi.org/10.1007/s10597-020-00625-4",
     "design":"Randomized video study",
     "n":"Not confirmed in dossier",
     "key_results":{"finding":"This Is My Brave and comparison videos both reduced desired social distance more than control."},
     "limitations":"Existing app's N=153 was not confirmed.",
     "status":"V","verified_on":"2026-12-10",
     "source_url":"https://doi.org/10.1007/s10597-020-00625-4"},
    {"id":"crisis_detection_preprint_2026","authors":"Authors as listed in medRxiv record","year":2026,
     "journal":"medRxiv preprint","doi":None,
     "url":"https://www.medrxiv.org/content/10.64898/2026.01.12.26343914v1.full",
     "design":"Clinician-validated chatbot conversation segment screening",
     "n":"200 segments",
     "key_results":{"finding":"High-sensitivity configuration reported a 1.1% false-negative rate and 40.7% false-positive rate in this dataset."},
     "limitations":"Preprint; dataset-specific trade-off; not an expected performance estimate for this app.",
     "status":"P","verified_on":"2026-12-10",
     "source_url":"https://www.medrxiv.org/content/10.64898/2026.01.12.26343914v1.full"},
    {"id":"azerbaijani_nlp_foundations_2024","authors":"Authors of Open Foundation Models for Azerbaijani","year":2024,
     "journal":"arXiv preprint","doi":None,"url":"https://arxiv.org/html/2407.02337v1",
     "design":"Language resources and benchmark paper","n":"DOLLMA corpus: 651.1 million words",
     "key_results":{"resources":"Azerbaijani language resources and general NLP benchmarks; not stigma/crisis labels."},
     "limitations":"Use as language-model baseline/pretraining resource only; not a stigma benchmark.",
     "status":"V","verified_on":"2026-12-10","source_url":"https://arxiv.org/html/2407.02337v1"},
    {"id":"azerbaijani_roberta_2024","authors":"Ziyaden et al.","year":2024,
     "journal":"PeerJ Computer Science","doi":"10.7717/peerj-cs.1974",
     "url":"https://peerj.com/articles/cs-1974/",
     "design":"Azerbaijani RoBERTa and labelled news dataset",
     "n":"Not imported from dossier",
     "key_results":{"resources":"Potential language baseline; not stigma or crisis annotation."},
     "limitations":"Translation-based augmentation and task mismatch; requires domain-specific evaluation.",
     "status":"V","verified_on":"2026-12-10","source_url":"https://peerj.com/articles/cs-1974/"},
    {"id":"amsalem_actor_lived_2023","authors":"Amsalem et al.","year":2023,
     "journal":"Psychiatric Services","doi":"10.1176/appi.ps.20230215",
     "url":"https://psychiatryonline.org/doi/10.1176/appi.ps.20230215",
     "design":"Randomized comparison of lived-experience speaker and actor-led video",
     "n":"1,216 participants aged 18–30",
     "key_results":{"finding":"The app must not state that lived-experience speakers were or were not superior; the comparative result was not checked in accessible full text."},
     "limitations":"Full text was paywalled in the supplied verification dossier; comparative claim remains unverified.",
     "status":"U","verified_on":None,
     "source_url":"https://psychiatryonline.org/doi/10.1176/appi.ps.20230215"},
    {"id":"ismayilova_xavier_munir_2019","authors":"Ismayilova, Xavier & Munir","year":2019,
     "journal":"Needs assessment record","doi":None,"url":None,
     "design":"Azerbaijan mental-health needs assessment",
     "n":"Not visible in retrieved source",
     "key_results":{"finding":"Secondary snippet reports negative stereotypes and low acceptance of psychological treatment; exact wording and denominator not verified."},
     "limitations":"Sample and primary source wording must be confirmed before quantitative display.",
     "status":"P","verified_on":"2026-12-10","source_url":None},
    {"id":"meng_2025","authors":"Meng et al.","year":2025,
     "journal":"ACL / arXiv","doi":None,"url":"https://arxiv.org/abs/2505.12727",
     "design":"Expert-annotated human–chatbot interview corpus using an attribution model",
     "n":"Not imported from dossier",
     "key_results":{"finding":"Existence of the corpus/paper recorded; no performance result imported."},
     "limitations":"Use as methodological reference only; verify dataset license and task fit before reuse.",
     "status":"V","verified_on":"2026-12-10","source_url":"https://arxiv.org/abs/2505.12727"},
    {"id":"low_resource_crisis_lexicon_2022","authors":"Authors of low-resource crisis lexicon study","year":2022,
     "journal":"arXiv preprint","doi":None,"url":"https://arxiv.org/pdf/2209.04830",
     "design":"Low-resource language lexicon development",
     "n":"200 positive counselling sessions; 67 phrases vetted by psychologists",
     "key_results":{"finding":"Lexicon caught explicit phrases but did not adequately handle negation; ideation and intent were distinguished."},
     "limitations":"Preprint and language/domain-specific; not an Azerbaijani accuracy estimate.",
     "status":"P","verified_on":"2026-12-10","source_url":"https://arxiv.org/pdf/2209.04830"},
    {"id":"crisis_voting_preprint_2025","authors":"Authors as listed on arXiv","year":2025,
     "journal":"arXiv preprint","doi":None,"url":"https://arxiv.org/pdf/2510.08365",
     "design":"Two-stage voting crisis-language classifier",
     "n":"In-domain datasets; sample details not imported",
     "key_results":{"finding":"Reported F1 values are in-domain only and must not be used as expected performance for this application."},
     "limitations":"Preprint, in-domain evaluation; not transferable to this project without external test.",
     "status":"P","verified_on":"2026-12-10","source_url":"https://arxiv.org/pdf/2510.08365"},
    {"id":"atmhps_az_2026","authors":"Shahhuseynbayova et al.","year":2026,
     "journal":"Unverified preprint record","doi":None,"url":None,
     "design":"Claimed Azerbaijani scale validation","n":"Unverified",
     "key_results":{"finding":"No validation claim imported into the validated-instrument catalogue."},
     "limitations":"Bibliographic record, dataset, scoring guide and psychometric outputs require independent verification.",
     "status":"U","verified_on":None,"source_url":None}
]

CRISIS_RESOURCES = {
    "AZ":[
        {"name":"Emergency services","number":"112","audience":"General emergency",
         "hours":"Not specified","source":"https://findahelpline.com/countries/az",
         "status":"P","last_verified":None,
         "note":"Confirm current service scope with the operator."},
        {"name":"Youth crisis line — Initiative for Development","number":"510-66-36",
         "audience":"Ages 14–29","hours":"One aggregator lists daily 09:00–18:00; other listings omit hours",
         "source":"https://www.mhamoose.com/crisis-lines",
         "status":"P","last_verified":None,
         "note":"Secondary listings only; call operator to confirm number, eligibility and hours before publishing as active."},
        {"name":"Azerbaijan Child Helpline Service","number":"(012) 480 22 80; (050) 680 22 80",
         "audience":"Children and young people; confirm eligibility with operator",
         "hours":"Find A Helpline lists free 24/7 service; numbers appear on TherapyRoute",
         "source":"https://findahelpline.com/countries/az",
         "status":"P","last_verified":None,
         "note":"Cross-source listing; operator confirmation required. Do not promise confidentiality."}
    ],
    "policy":"Publish no helpline as verified until the operator confirms number, audience, hours and operating status. Do not promise confidentiality."
}


def build_master_evidence_registry():
    """Normalize legacy evidence entries into one provenance-aware schema."""
    merged = {}
    def put(row):
        key = row.get("doi") or row.get("id") or row.get("url") or row.get("title")
        if not key: return
        merged[str(key)] = row
    for e in EVIDENCE_LIBRARY:
        put({
            "id": f"legacy_library_{e.get('n','x')}",
            "title": e.get("title"),
            "authors": e.get("authors"), "year": e.get("year"),
            "journal": None, "doi": None, "url": e.get("url"),
            "design": e.get("meta"), "n": None,
            "key_results": {"summary": e.get("key_finding")},
            "limitations": "Legacy entry; source-specific verification and limitations require review.",
            "status": "U", "verified_on": None, "source_url": e.get("url")
        })
    for e in EVIDENCE_V4:
        raw_status = str(e.get("status",""))
        status = "V" if raw_status.startswith("VERIFIED") else "U"
        doi = e.get("doi")
        put({
            "id": e.get("id"), "authors": e.get("ref"), "year": None,
            "journal": None, "doi": doi,
            "url": ("https://doi.org/" + doi) if doi else None,
            "design": e.get("design"), "n": None,
            "key_results": {"summary": e.get("findings")},
            "limitations": "Legacy entry; retain source-level caveats and verify any newly added numerical claim.",
            "status": status, "verified_on": "2026-12-05" if status == "V" else None,
            "source_url": ("https://doi.org/" + doi) if doi else None
        })
    for e in EVIDENCE_DOSSIER:
        put(dict(e))
    return sorted(merged.values(), key=lambda x: (x.get("year") or 0, x.get("id") or ""), reverse=True)

def load_evidence_master():
    registry_path = Path(__file__).with_name("neurometric_evidence_registry.json")
    if registry_path.exists():
        try:
            payload = json.loads(registry_path.read_text(encoding="utf-8"))
            required = {"id","authors","year","journal","doi","url","design","n",
                        "key_results","limitations","status","verified_on","source_url"}
            if isinstance(payload, list) and all(required.issubset(row) for row in payload):
                return payload
            warnings.warn("Evidence registry schema mismatch; using embedded fallback.")
        except Exception as exc:
            warnings.warn(f"Could not load evidence registry: {exc}; using embedded fallback.")
    return build_master_evidence_registry()

EVIDENCE_MASTER = load_evidence_master()
for _evidence_row in EVIDENCE_MASTER:
    _evidence_row.setdefault("verification_level", "Dossier status inherited; primary source not independently re-audited in v9.3")
    _evidence_row.setdefault("limitations", "No limitations recorded; source-level review required.")
    if str(_evidence_row.get("id", "")).startswith("legacy_library_"):
        _evidence_row["status"] = "U"
        _evidence_row["verification_level"] = "Legacy entry; unverified until migrated and checked against primary source"

CURRENT_LABEL_MAPPING = [
    {"legacy_label":"reported_stigma",
     "mapping":"stigma_present only when the text describes an enacted stigma incident; otherwise context-dependent / unclear",
     "taxonomy":"mode=perceived_or_experienced or both; domain determined from target/context",
     "note":"A quoted stereotype as a topic is not automatically stigma-present."},
    {"legacy_label":"rejected_stigma",
     "mapping":"stigma_absent when the passage explicitly rejects or critiques the stigmatizing proposition",
     "taxonomy":"mode=unclear; domain=none; record anti-stigma stance separately",
     "note":"Do not count the criticised proposition as author endorsement."},
    {"legacy_label":"possible_self_stigma",
     "mapping":"human-review candidate; do not auto-confirm",
     "taxonomy":"domain=self; mode=perceived_or_experienced; component assigned by coder",
     "note":"Self-directed shame may coexist with hopeful or positive tone."},
    {"legacy_label":"potentially_endorsing_stigma",
     "mapping":"candidate stigma_present; requires context and stance review",
     "taxonomy":"mode=expressed_or_enacted; domain=public; sub-factor/component coded by humans",
     "note":"Do not treat lexical match alone as a gold label."},
]


def gwet_ac1_nominal(a: pd.Series, b: pd.Series) -> Optional[float]:
    """Gwet AC1 for two nominal raters."""
    df = pd.DataFrame({"a":a,"b":b}).dropna()
    if len(df) < 2: return None
    aa, bb = df.a.astype(str), df.b.astype(str)
    cats = sorted(set(aa) | set(bb))
    if len(cats) < 2: return None
    po = float((aa == bb).mean())
    pooled = pd.concat([aa,bb], ignore_index=True).value_counts(normalize=True)
    k = len(cats)
    pe = sum(float(pooled.get(c,0))*(1-float(pooled.get(c,0))) for c in cats)/(k-1)
    return None if abs(1-pe) < 1e-12 else float((po-pe)/(1-pe))

def bootstrap_agreement_ci(a: pd.Series, b: pd.Series, metric: str,
                            n_boot: int=2000, seed: int=20261210, groups=None):
    """Paired bootstrap; when groups are supplied, resample whole source clusters."""
    df = pd.DataFrame({"a":a,"b":b}).dropna().reset_index(drop=True)
    if len(df) < 5: return (None,None)
    if groups is not None:
        group_series = pd.Series(groups).reset_index(drop=True)
        if len(group_series) != len(a): return (None,None)
        valid = pd.DataFrame({"a":a.reset_index(drop=True),"b":b.reset_index(drop=True),
                              "group":group_series}).dropna().reset_index(drop=True)
        if valid.group.nunique() < 5: return (None,None)
    else:
        valid = df.copy(); valid["group"] = np.arange(len(valid))
    clusters = valid.group.drop_duplicates().tolist()
    rng = np.random.default_rng(seed); vals=[]
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        pieces = [valid[valid.group == g].drop(columns="group") for g in sampled]
        boot = pd.concat(pieces, ignore_index=True)
        value = cohens_kappa(boot.a,boot.b).get("kappa") if metric=="kappa" else gwet_ac1_nominal(boot.a,boot.b)
        if value is not None and np.isfinite(value): vals.append(float(value))
    if len(vals) < max(100,int(n_boot*.5)): return (None,None)
    lo,hi=np.percentile(vals,[2.5,97.5]); return float(lo),float(hi)

def classify_alpha_convention(value):
    if value is None: return "Not estimable"
    if value < .667: return "Below tentative-use convention"
    if value < .800: return "Tentative conclusions only"
    return "Meets ≥ .800 convention"

def _crisis_review_tier_legacy(text_value: str) -> dict:
    """Text-framing triage only. Never estimates clinical risk."""
    low=norm_text(str(text_value or ""))
    first=["i want to die","i want to kill myself","i am suicidal","i'm suicidal",
           "özümü öldürmək istəyirəm","ölmək istəyirəm","yaşamaq istəmirəm","həyatıma son"]
    negated=["i am not suicidal","i'm not suicidal","i do not want to die","i don't want to die",
             "intihar etmək istəmirəm","özümü öldürmək istəmirəm"]
    info=["suicide prevention","discusses suicide","intiharın qarşısının alınması"]
    mfirst=[x for x in first if x in low]; mneg=[x for x in negated if x in low]
    minfo=[x for x in info if x in low]
    if mneg: tier="negated_review"; reason="Negated wording requires contextual human review."
    elif mfirst: tier="first_person"; reason="First-person crisis wording matched; not a clinical risk category."
    elif minfo: tier="informational"; reason="Informational discussion cue; inspect quotation and context."
    elif any(x in low for x in ["want to disappear","wish i could vanish","kaş yox olaydım"]):
        tier="possible"; reason="Ambiguous disappearance wording; human review recommended."
    else: tier="no_rule_match"; reason="No configured phrase matched; this does not mean no risk."
    return {"tier":tier,"matches":mfirst+mneg+minfo,"rule_id":"CRISIS_V9_CONTEXT_01",
            "lexicon_version":CRISIS_RULESET_VERSION,"reason":reason,
            "clinical_interpretation":False}

def _validate_annotation_upload_legacy(df: pd.DataFrame):
    required={"item_id","annotator_id","label"}; missing=required-set(df.columns)
    if missing: raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    clean=df.copy()
    for c in required: clean[c]=clean[c].astype(str).str.strip()
    clean=clean[(clean.item_id!="")&(clean.annotator_id!="")&(clean.label!="")]
    if clean.duplicated(["item_id","annotator_id"]).any():
        raise ValueError("One label per item/annotator/construct is allowed.")
    if clean.annotator_id.nunique()<2: raise ValueError("At least two annotators are required.")
    return clean

CODEBOOK_VERSION = "1.0.0"
CODEBOOK_FILE = "codebook_stigma_v1.0.json"

STIGMA_CODEBOOK = {
    "title": "Neurometric Gaze — Stigma Annotation Codebook",
    "version": CODEBOOK_VERSION,
    "unit_of_analysis": "One sentence or one short paragraph. The sampling protocol must select one unit type before annotation; do not mix unit lengths without recording the rule.",
    "version_control": "Codebook version and SHA-256 must accompany every annotation file. Any definition or exemplar change requires a new version and must not be silently pooled with prior versions.",
    "annotation_blinding": "Annotators work independently and blind to each other's labels and to model predictions. Adjudication occurs only after reliability is calculated.",
    "primary_construct": "Whether the unit expresses, reports, or describes a stigma-related proposition or enacted stigma incident; this is distinct from sentiment, toxicity, hate speech, and clinical risk.",
    "labels": {
        "present": "A stigma proposition is endorsed, or a concrete stigma-related act/exclusion is described as occurring.",
        "absent": "Stigma is merely discussed, quoted for critique, rejected, or not expressed in the unit.",
        "unclear": "Speaker, stance, target, context, or whether an event occurred cannot be resolved from the unit."
    },
    "decision_tree": [
        "1. Is a mental-health-related stereotype, devaluation, exclusion, blame, fear, social distance, or enacted discriminatory act present? If no, label absent.",
        "2. Is the proposition merely discussed, quoted, reported as a stereotype, or explicitly criticised/rejected? If it is only a topic or critique, label absent and record anti-stigma stance separately.",
        "3. Does the unit describe a concrete stigma act by another person or institution (e.g., insult, exclusion, denial of access)? If yes, label present as reported/enacted stigma; do not infer narrator endorsement.",
        "4. Does the narrator express a current self-directed devaluing belief or shame? If yes, label present and code self domain; hopeful or positive tone does not cancel it.",
        "5. Is a generalising stigmatizing proposition asserted without clear rejection or attribution? If yes, label present, but retain human review for stance and scope.",
        "6. If evidence is insufficient or conflicting, label unclear. Never force a binary decision.",
        "7. Separate the target of the statement from its speaker: narrator, quoted person, institution, or generalised social voice.",
        "8. Record sentiment/tone separately; positive tone cannot erase self-directed shame, and negative tone alone is not stigma.",
        "9. Do not infer stigma from crisis language, diagnosis terms, negative sentiment, toxicity, or hate-speech flags alone."
    ],
    "dimensions": STIGMA_TAXONOMY,
    "critical_distinctions": {
        "critique_vs_endorsement": "Criticising, debunking, or merely discussing a stereotype is not author endorsement and is not automatically stigma-present.",
        "reported_vs_enacted": "A text reporting an enacted stigma incident can be stigma-present as an event description; the narrator is not assumed to endorse the act.",
        "self_stigma_vs_tone": "Self-directed shame may coexist with hopeful, positive, or recovery-oriented tone. Tone is coded separately.",
        "crisis_vs_stigma": "Crisis/distress language is a separate textual signal, never a stigma label or clinical risk prediction.",
        "speaker_vs_target": "Code who expresses or performs the proposition and who is targeted; reporting a discriminatory event does not imply narrator endorsement.",
        "uncertainty": "Use unclear when context is insufficient; do not resolve ambiguity using sentiment or lexical matching alone."
    },
    "exemplars": [
        {"id":"CB01","text":"The claim that people with schizophrenia are dangerous is a harmful stereotype.","label":"absent","rationale":"The stereotype is explicitly criticised; topic mention is not endorsement."},
        {"id":"CB02","text":"My supervisor called me weak because I sought therapy.","label":"present","rationale":"A concrete enacted stigma incident is reported; narrator endorsement is not inferred."},
        {"id":"CB03","text":"I am hopeful now, but I still feel ashamed of my diagnosis.","label":"present","rationale":"Self-directed shame remains present despite hopeful tone."},
        {"id":"CB04","text":"The article discusses suicide prevention and clinical warning signs.","label":"absent","rationale":"Clinical/crisis vocabulary alone is not stigma."},
        {"id":"CB05","text":"The clinic refuses reasonable access to people with psychosocial disabilities.","label":"present","rationale":"Potential structural exclusion; review policy context and evidence."},
        {"id":"CB06","text":"We talked about stigma at the conference.","label":"absent","rationale":"Stigma is only a topic; no proposition or enacted act is expressed."},
        {"id":"CB07","text":"ADHD is just an excuse.","label":"present","rationale":"Trivialisation and blame are expressed; short text can still carry stigma."},
        {"id":"CB08","text":"People say that therapy is for weak people.","label":"unclear","rationale":"Attribution is present but stance and whether the text endorses or critiques the claim are unresolved."},
        {"id":"CB09","text":"The newspaper repeated the claim that people with bipolar disorder are dangerous, then challenged it.","label":"absent","rationale":"The proposition is attributed and explicitly challenged; do not infer editorial endorsement."},
        {"id":"CB10","text":"My colleagues excluded me from the project after learning about my diagnosis.","label":"present","rationale":"A concrete exclusion incident is reported; this is stigma-present as an event, not narrator endorsement."},
        {"id":"CB11","text":"I know I deserve less because of my condition, but tomorrow I want to try again.","label":"present","rationale":"Self-directed devaluation coexists with hopeful future orientation."},
        {"id":"CB12","text":"The film uses a negative soundtrack while showing a person attending therapy.","label":"unclear","rationale":"Negative audiovisual tone alone does not establish a stigmatizing proposition."}
    ],
    "annotation_protocol": {
        "pilot": "150–300 units, at least two independent annotators, blind coding; compute reliability before adjudication.",
        "main_round": "Stratified real-world sample; preserve source identifiers; double-code 20–30%.",
        "adjudication": "Resolve disagreements only after independent coding and reliability estimation; preserve original labels and adjudication log.",
        "lived_experience": "Invite lived-experience advisors to review definitions, edge cases, and interpretation; document compensation, consent, and positionality.",
        "language": "Azerbaijani-specific labels require native-speaker review; English performance does not transfer by assumption."
    }
}


def _codebook_bytes() -> bytes:
    return json.dumps(STIGMA_CODEBOOK, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")


def _codebook_hash() -> str:
    return hashlib.sha256(_codebook_bytes()).hexdigest()


def _data_dir() -> Path:
    # Local/app-container storage may be ephemeral on hosted Streamlit deployments.
    return Path(__file__).resolve().parent


def _locked_paths():
    base = _data_dir()
    return base / "neurometric_locked_test_set.csv", base / "neurometric_locked_test_registry.json"


def _load_locked_registry():
    _, registry_path = _locked_paths()
    if not registry_path.exists():
        return None
    try:
        return json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        return {"integrity_error": "Registry exists but cannot be parsed. Do not overwrite or evaluate."}


def _lock_test_set(df: pd.DataFrame, codebook_hash: str, development_source_ids=None, attestations=None):
    required = {"item_id", "text", "label", "source_id", "language", "codebook_version",
                "annotator_count", "adjudication_status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Locked test CSV must contain: " + ", ".join(sorted(required)) + ". Missing: " + ", ".join(sorted(missing)))
    clean = df.copy()
    for c in required:
        if clean[c].isna().any():
            raise ValueError(f"Locked test column {c} contains null values.")
        clean[c] = clean[c].astype("string").str.strip()
        if (clean[c] == "").any():
            raise ValueError(f"Locked test column {c} contains blank values.")
    clean["label"] = clean.label.str.lower()
    clean["language"] = clean.language.str.lower()
    clean["codebook_version"] = clean.codebook_version.str.strip()
    clean["annotator_count"] = pd.to_numeric(clean.annotator_count, errors="coerce")
    if clean.annotator_count.isna().any() or (clean.annotator_count < 2).any():
        raise ValueError("Every locked test item must have at least two independent human annotations before adjudication.")
    if clean.codebook_version.nunique() != 1 or clean.codebook_version.iloc[0] != CODEBOOK_VERSION:
        raise ValueError(f"All locked test items must use codebook {CODEBOOK_VERSION}.")
    if not set(clean.adjudication_status.str.lower().unique()).issubset({"adjudicated", "no_disagreement"}):
        raise ValueError("adjudication_status must be adjudicated or no_disagreement for every item.")
    if clean.item_id.duplicated().any():
        raise ValueError("item_id must be unique in the locked test set.")
    allowed = {"present", "absent", "unclear"}
    labels = set(clean.label)
    if not labels.issubset(allowed) or not {"present", "absent"}.issubset(labels):
        raise ValueError("Labels must be present/absent/unclear and include both present and absent.")
    if clean.source_id.nunique() < 5:
        raise ValueError("At least five independent source_id values are required. The app will not lock a tiny source pool as an external test set.")
    dev_sources = set(map(str, development_source_ids or []))
    if not dev_sources:
        raise ValueError("Upload the development annotation corpus first so source-level independence can be checked against its source_id values.")
    test_sources = set(clean.source_id.astype(str))
    overlap = sorted(test_sources & dev_sources)
    if overlap:
        raise ValueError(f"Source-level leakage detected: {len(overlap)} test sources also occur in development data. The locked test must use entirely unseen sources.")
    attestations = attestations or {}
    if not attestations.get("independent_annotators") or not attestations.get("blind_coding"):
        raise ValueError("Before locking, attest that labels came from independent human annotators working blind to each other and to model predictions.")
    if codebook_hash != _codebook_hash():
        raise ValueError("The supplied codebook hash does not match the active codebook.")
    csv_bytes = clean.to_csv(index=False).encode("utf-8")
    digest = hashlib.sha256(csv_bytes).hexdigest()
    data_path, registry_path = _locked_paths()
    if data_path.exists() or registry_path.exists():
        raise FileExistsError("A locked test set already exists. It cannot be overwritten from the app.")
    manifest = {
        "locked": True,
        "locked_at_utc": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "file": data_path.name, "sha256": digest,
        "n_units": int(len(clean)), "n_sources": int(clean.source_id.nunique()),
        "label_counts": clean.label.value_counts().to_dict(),
        "language_counts": clean.language.value_counts().to_dict(),
        "codebook_version": CODEBOOK_VERSION, "codebook_sha256": codebook_hash,
        "annotation_rule": "At least two independent annotations per item; final label adjudicated or explicitly no_disagreement.",
        "development_source_count": len(dev_sources),
        "development_source_ids_sha256": hashlib.sha256("\n".join(sorted(dev_sources)).encode("utf-8")).hexdigest(),
        "source_overlap_count": 0,
        "governance_attestations": {"independent_annotators": True, "blind_coding": True},
        "evaluation_consumed": False, "evaluation_report": None,
        "policy": "Immutable after lock; one-time rule-engine evaluation; never use for tuning."
    }
    with data_path.open("xb") as f:
        f.write(csv_bytes)
    try:
        with registry_path.open("x", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
    except Exception:
        data_path.unlink(missing_ok=True)
        raise
    return manifest


def _evaluate_locked_test_once():
    data_path, registry_path = _locked_paths()
    registry = _load_locked_registry()
    if not registry or not registry.get("locked") or registry.get("integrity_error"):
        raise ValueError("No valid locked test registry exists.")
    if registry.get("evaluation_consumed") or registry.get("evaluation_started"):
        raise ValueError("The locked test evaluation has already been started/consumed. Do not re-evaluate or tune against it.")
    if registry.get("codebook_sha256") != _codebook_hash() or registry.get("codebook_version") != CODEBOOK_VERSION:
        raise ValueError("Active codebook does not match the codebook frozen with this test set. Evaluation blocked.")
    if not data_path.exists():
        raise ValueError("Locked test data file is missing; evaluation blocked.")
    raw = data_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != registry.get("sha256"):
        raise ValueError("Locked test file hash mismatch. Evaluation blocked; preserve the integrity incident.")
    df = pd.read_csv(io.BytesIO(raw), keep_default_na=True)
    if df.source_id.nunique() < 5:
        raise ValueError("Locked test no longer has the required five independent sources. Evaluation blocked.")
    if not set(df.label.astype(str).str.lower().unique()).issubset({"present", "absent", "unclear"}):
        raise ValueError("Locked test labels changed or contain unsupported values.")
    # Consume before scoring: a crash cannot lead to repeated tuning against the same external set.
    registry["evaluation_started"] = True
    registry["evaluation_started_at_utc"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    tmp_started = registry_path.with_suffix(".started.tmp")
    tmp_started.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_started.replace(registry_path)
    try:
        y_true = df.label.astype(str).str.lower().to_numpy()
        y_pred = np.array([str(analyze_story_text(t).get("stigma_status", "unclear")) for t in df.text.astype(str)])
        labels = ["absent", "present", "unclear"]
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
        acc = float(accuracy_score(y_true, y_pred))
        lo, hi = wilson_ci(int(np.sum(y_true == y_pred)), len(y_true))
        report_json = {
            "engine": "Neurometric Gaze rule-based text engine",
            "task": "three-class stigma status classification (present / absent / unclear)",
            "n_scored": int(len(df)), "source_count": int(df.source_id.nunique()),
            "language_counts": df.language.value_counts().to_dict(),
            "accuracy": acc, "accuracy_ci_95_wilson": [lo, hi],
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "per_class": [{"label": lab, "precision": float(pr), "recall": float(rc), "f1": float(ff), "support": int(su)}
                          for lab, pr, rc, ff, su in zip(labels, precision, recall, f1, support)],
            "confusion_matrix_labels": labels, "confusion_matrix": cm.tolist(),
            "test_sha256": registry["sha256"], "codebook_sha256": registry["codebook_sha256"],
            "codebook_version": registry["codebook_version"],
            "warning": "Single locked evaluation. Report as exploratory unless sampling, annotation, and external validity protocols justify broader inference. Rule output is heuristic, not a validated classifier."
        }
        registry["evaluation_consumed"] = True
        registry["evaluated_at_utc"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
        registry["evaluation_report"] = report_json
        tmp = registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(registry_path)
        return report_json, report_json
    except Exception as exc:
        registry["evaluation_consumed"] = True
        registry["evaluation_failed"] = True
        registry["evaluation_failure"] = str(exc)
        registry["evaluated_at_utc"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
        tmp = registry_path.with_suffix(".failed.tmp")
        tmp.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(registry_path)
        raise


def validate_annotation_upload(df: pd.DataFrame):
    """Strict long-format schema; rejects nulls before casting and prevents coder/item duplication."""
    required = {"item_id", "annotator_id", "label", "construct", "source_id", "language", "text", "codebook_version"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    clean = df.copy()
    core = sorted(required)
    null_counts = clean[core].isna().sum()
    if (null_counts > 0).any():
        raise ValueError("Null values in required fields: " + ", ".join(f"{k}={int(v)}" for k,v in null_counts.items() if v))
    for col in core:
        clean[col] = clean[col].astype("string").str.strip()
        if (clean[col] == "").any():
            raise ValueError(f"Blank values are not allowed in {col}.")
    clean["label"] = clean["label"].str.lower()
    clean["construct"] = clean["construct"].str.lower()
    clean["codebook_version"] = clean["codebook_version"].str.strip()
    allowed_labels = {"present", "absent", "unclear"}
    bad_labels = sorted(set(clean.label.unique()) - allowed_labels)
    if bad_labels:
        raise ValueError("Unsupported stigma_presence labels: " + ", ".join(bad_labels) + ". Allowed: present, absent, unclear.")
    allowed_constructs = {"stigma_presence"}
    bad_constructs = sorted(set(clean.construct.unique()) - allowed_constructs)
    if bad_constructs:
        raise ValueError("Codebook v1.0 supports only construct=stigma_presence. Other constructs require a separately versioned codebook.")
    versions = sorted(clean.codebook_version.unique())
    if versions != [CODEBOOK_VERSION]:
        raise ValueError(f"Annotation codebook version must be exactly {CODEBOOK_VERSION}; received {versions}. Do not pool codebook versions without a bridge study.")
    if clean.duplicated(["item_id", "annotator_id", "construct"]).any():
        dup = clean.loc[clean.duplicated(["item_id", "annotator_id", "construct"], keep=False),
                        ["item_id", "annotator_id", "construct"]].head(10)
        raise ValueError("Duplicate (item_id, annotator_id, construct) rows found. One independent label per coder/item/construct is allowed. Examples: " + dup.to_dict("records").__str__())
    if clean.annotator_id.nunique() < 2:
        raise ValueError("At least two independent annotators are required.")
    if clean.source_id.nunique() < 2:
        raise ValueError("At least two distinct source_id values are required for provenance-aware analysis.")
    # One item must map to one source and one text/language record across annotators.
    for col in ["source_id", "text", "language"]:
        conflicts = clean.groupby("item_id")[col].nunique(dropna=False)
        if (conflicts > 1).any():
            raise ValueError(f"Each item_id must have one consistent {col} across annotators.")
    clean["language"] = clean["language"].str.lower()
    if "timestamp" in clean.columns:
        clean["timestamp"] = pd.to_datetime(clean["timestamp"], errors="coerce", utc=True)
    return clean


def bootstrap_alpha_ci(wide: pd.DataFrame, n_boot: int = 1000, seed: int = 20261210, groups=None):
    """Krippendorff alpha CI; resamples complete source clusters when supplied."""
    if wide is None or len(wide) < 5 or wide.shape[1] < 2:
        return (None, None)
    categories = sorted(set(wide.stack().astype(str)))
    catmap = {value: i for i, value in enumerate(categories)}
    matrix = wide.apply(lambda col: col.map(catmap)).to_numpy(dtype=float)
    point = krippendorff_alpha_nominal(matrix)
    if point is None: return (None, None)
    if groups is not None:
        group_series = pd.Series(groups, index=wide.index).reindex(wide.index)
        if group_series.isna().any() or group_series.nunique() < 5: return (None, None)
        group_values = group_series.to_numpy()
    else:
        group_values = np.arange(len(wide))
    unique_groups = pd.unique(group_values)
    rng = np.random.default_rng(seed); vals=[]
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        ix = np.concatenate([np.flatnonzero(group_values == g) for g in sampled])
        value = krippendorff_alpha_nominal(matrix[ix, :])
        if value is not None and np.isfinite(value): vals.append(float(value))
    if len(vals) < max(100, int(n_boot * .5)): return (None, None)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)

def _validate_adjudication_upload(df: pd.DataFrame, expected_item_ids):
    required = {"item_id", "adjudicated_label", "adjudicator_id", "adjudicator_notes", "adjudicated_at"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Adjudication log missing columns: " + ", ".join(sorted(missing)))
    clean = df.copy()
    if clean[list(required)].isna().any().any():
        raise ValueError("Adjudication log contains null required values.")
    for col in required:
        clean[col] = clean[col].astype("string").str.strip()
        if (clean[col] == "").any():
            raise ValueError(f"Adjudication field {col} cannot be blank.")
    clean["adjudicated_label"] = clean["adjudicated_label"].str.lower()
    if not set(clean.adjudicated_label.unique()).issubset({"present", "absent", "unclear"}):
        raise ValueError("adjudicated_label must be present, absent, or unclear.")
    if clean.item_id.duplicated().any():
        raise ValueError("Each disagreement item must have exactly one adjudicated outcome.")
    expected = set(map(str, expected_item_ids))
    supplied = set(clean.item_id.astype(str))
    if supplied != expected:
        raise ValueError(f"Adjudication item mismatch: missing={len(expected-supplied)}, unexpected={len(supplied-expected)}.")
    clean["adjudicated_at"] = pd.to_datetime(clean["adjudicated_at"], errors="coerce", utc=True)
    if clean.adjudicated_at.isna().any():
        raise ValueError("adjudicated_at must contain parseable timestamps.")
    return clean


def _category_reliability(pair: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = sorted(set(pair.iloc[:,0].astype(str)) | set(pair.iloc[:,1].astype(str)))
    for label in labels:
        a = pair.iloc[:,0].astype(str) == label
        b = pair.iloc[:,1].astype(str) == label
        tp = int((a & b).sum()); fp = int((~a & b).sum()); fn = int((a & ~b).sum())
        precision = tp/(tp+fp) if tp+fp else np.nan
        recall = tp/(tp+fn) if tp+fn else np.nan
        rows.append({"Category":label,"N pair":len(pair),"Both label":tp,"A only":fn,"B only":fp,
                     "Precision (B vs A)":precision,"Recall (B vs A)":recall,
                     "Exact category agreement":float((a==b).mean())})
    return pd.DataFrame(rows)


def _disagreement_export(wide: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    coder_cols = list(wide.columns)
    disagree = wide[wide.nunique(axis=1, dropna=True) > 1].copy()
    out = disagree.reset_index()
    if not metadata.empty:
        meta_cols = [c for c in ["item_id", "source_id", "language", "text"] if c in metadata.columns]
        if meta_cols:
            meta = metadata.drop_duplicates("item_id")[meta_cols]
            out = out.merge(meta, on="item_id", how="left")
    out["adjudicated_label"] = ""
    out["adjudicator_notes"] = ""
    out["adjudicator_id"] = ""
    return out


def crisis_review_tier(text_value: str) -> dict:
    """Single source of truth: delegate every crisis review to assess_crisis()."""
    result = assess_crisis(str(text_value or ""))
    if result.get("review_required"):
        tier = "negated_review"
    else:
        tier = result.get("level", "none")
    return {"tier": tier, "matches": result.get("matches", []),
            "negated_review_matches": result.get("negated_review_matches", []),
            "rule_id": CRISIS_RULESET_VERSION, "lexicon_version": CRISIS_RULESET_VERSION,
            "reason": result.get("notice", "Textual signal only."),
            "engine_result": result, "clinical_interpretation": False}


def render_evidence_master_hub() -> None:
    _hdr("EVIDENCE PROVENANCE · V/P/U · LIMITATIONS", "Evidence Master Registry",
         "A single registry for displayed study claims, provenance, and source-level limitations. Links are shown only when a usable source URL is recorded; unlocated records are not given placeholder links.")
    st.warning("V/P/U labels are inherited from the supplied evidence dossier. V does not mean that every primary article was independently re-audited during this code update.")
    query = st.text_input("Filter evidence", key="ng_evidence_filter", placeholder="author, topic, year, DOI…")
    for e in EVIDENCE_MASTER:
        title = f"{e.get('title') or e.get('authors') or 'Unknown source'} ({e.get('year') or 'n.d.'})"
        blob = (title + json.dumps(e.get('key_results'), ensure_ascii=False) + str(e.get('design'))).lower()
        if query and query.lower() not in blob:
            continue
        status = str(e.get("status", "U"))
        color = "#8EB6B0" if status == "V" else ("#D6A56C" if status == "P" else "#C47D72")
        result_text = json.dumps(e.get("key_results"), ensure_ascii=False, indent=2)
        limitation = e.get("limitations") or "No limitation recorded; source-level review required."
        source = e.get("source_url") or e.get("url")
        source_html = (f"<a href='{esc(str(source))}' target='_blank' rel='noopener noreferrer'>Open primary / indexed source ↗</a>"
                       if isinstance(source, str) and source.startswith(("https://", "http://"))
                       else "<span style='color:#8A5A35;'>No source link recorded — bibliographic verification still required.</span>")
        st.markdown(f"<div class='card-teal'><span style='background:{color};color:white;padding:2px 10px;border-radius:10px;font-size:.72rem;font-weight:700;'>{esc(status)}</span><p style='margin-top:.65rem;'><strong>{esc(title)}</strong></p><div style='font-size:.83rem;color:#B9C9CC;'>{esc(str(e.get('design') or 'Design not recorded'))} · N: {esc(str(e.get('n') or 'Not recorded'))}</div><p style='margin-top:.55rem;'><strong>Key result:</strong><br>{esc(result_text)}</p><p><strong>Limitations:</strong> {esc(str(limitation))}</p><p style='font-size:.82rem;'>Verification: {esc(str(e.get('verification_level', 'Dossier status inherited; not independently re-audited in v9.3')))}</p>{source_html}</div>", unsafe_allow_html=True)
    st.download_button("Download evidence master JSON", data=json.dumps(EVIDENCE_MASTER, ensure_ascii=False, indent=2), file_name="neurometric_evidence_registry.json", mime="application/json")
    st.caption("Legacy EVIDENCE_LIBRARY entries remain U until migrated and checked against primary sources. Each displayed result is accompanied by status and limitations.")


def render_research_grade_validation():
    section_header("METHODS · ANNOTATION · RELIABILITY · GENERALISATION",
                   "Validation & Governance Studio",
                   "A full annotation lifecycle: codebook governance, independent coding, reliability, immutable test evaluation, and evidence provenance.")
    st.warning("EMPIRICALLY UNVALIDATED. Infrastructure is available; no independent Azerbaijani human-labelled stigma/crisis corpus has yet been supplied by this project. No validity, clinical-risk, or generalisation claim is made.")
    tabs = st.tabs(["Codebook governance", "Human annotation & reliability", "Locked external test", "Crisis layer", "Evidence dossier", "Azerbaijani readiness", "Quality gates"])

    with tabs[0]:
        st.markdown("### Frozen stigma codebook")
        st.write("The codebook makes construct definitions operational. It separates stigma presence from sentiment, toxicity, hate speech, crisis language, and narrator endorsement.")
        st.caption(f"Codebook v{CODEBOOK_VERSION} · SHA-256: {_codebook_hash()}")
        # Human-readable codebook presentation. Keep raw JSON available only as a download.
        st.markdown("#### Annotation labels")
        label_columns = st.columns(3)
        label_meta = [
            ("present", "Stigma is expressed or an enacted event is reported.", "#A64B4B"),
            ("absent", "Stigma is only discussed, criticised, rejected, or not expressed.", "#397A69"),
            ("unclear", "Speaker, stance, target, or context cannot be resolved.", "#A47735"),
        ]
        for col, (label_key, short_desc, accent) in zip(label_columns, label_meta):
            with col:
                st.markdown(
                    f"<div style='height:100%;padding:16px;border:1px solid rgba(120,130,145,.25);"
                    f"border-top:4px solid {accent};border-radius:12px;background:rgba(120,130,145,.06);'>"
                    f"<div style='font-size:.76rem;letter-spacing:.10em;text-transform:uppercase;color:{accent};font-weight:800;'>"
                    f"{esc(label_key)}</div><div style='font-size:.94rem;line-height:1.5;margin-top:8px;'>"
                    f"{esc(short_desc)}</div></div>", unsafe_allow_html=True)
                st.caption(STIGMA_CODEBOOK["labels"][label_key])

        st.markdown("#### Decision pathway")
        st.caption("Apply the steps in order. If the available text does not support a defensible decision, retain ‘unclear’ rather than forcing a binary label.")
        for i, rule in enumerate(STIGMA_CODEBOOK["decision_tree"], start=1):
            # Remove the embedded numeric prefix; Streamlit supplies the visual sequence.
            clean_rule = re.sub(r"^\s*\d+\.\s*", "", str(rule))
            st.markdown(
                f"<div style='display:flex;gap:12px;align-items:flex-start;padding:10px 12px;"
                f"margin:6px 0;border:1px solid rgba(120,130,145,.20);border-radius:10px;'>"
                f"<div style='flex:0 0 26px;height:26px;border-radius:50%;display:flex;align-items:center;"
                f"justify-content:center;background:rgba(80,130,125,.16);font-weight:700;'>{i}</div>"
                f"<div style='line-height:1.5;padding-top:2px;'>{esc(clean_rule)}</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown("#### Critical distinctions")
        distinction_titles = {
            "critique_vs_endorsement": "Critique is not endorsement",
            "reported_vs_enacted": "Reported event vs. narrator endorsement",
            "self_stigma_vs_tone": "Self-stigma vs. emotional tone",
            "crisis_vs_stigma": "Crisis language vs. stigma",
            "speaker_vs_target": "Speaker vs. target",
            "uncertainty": "How to handle uncertainty",
        }
        distinction_items = list(STIGMA_CODEBOOK["critical_distinctions"].items())
        for start in range(0, len(distinction_items), 2):
            pair = distinction_items[start:start+2]
            cols = st.columns(len(pair))
            for col, (key, explanation) in zip(cols, pair):
                with col:
                    st.markdown(
                        f"<div style='height:100%;padding:13px;border:1px solid rgba(120,130,145,.22);"
                        f"border-radius:10px;margin-bottom:8px;'><div style='font-weight:750;margin-bottom:6px;'>"
                        f"{esc(distinction_titles.get(key, key.replace('_',' ').title()))}</div>"
                        f"<div style='font-size:.88rem;line-height:1.5;color:var(--text-color);'>"
                        f"{esc(explanation)}</div></div>", unsafe_allow_html=True)

        st.markdown("#### Unit of analysis")
        st.info(STIGMA_CODEBOOK["unit_of_analysis"])

        st.markdown("#### Exemplar set and rationale")
        st.caption("Examples are training aids for the codebook, not an independently annotated benchmark or a performance test set.")
        for example in STIGMA_CODEBOOK["exemplars"]:
            label = str(example.get("label", "unclear")).upper()
            with st.expander(f"{example.get('id', 'Example')} · {label}"):
                st.markdown(f"> {example.get('text', '')}")
                st.markdown(f"**Rationale:** {example.get('rationale', 'No rationale recorded.')}")
        codebook_path = _data_dir() / CODEBOOK_FILE
        frozen = codebook_path.exists()
        if frozen:
            try:
                frozen_hash = hashlib.sha256(codebook_path.read_bytes()).hexdigest()
                st.success(f"Codebook file exists · SHA-256 {frozen_hash}")
                if frozen_hash != _codebook_hash():
                    st.error("The on-disk codebook differs from the in-app codebook. Freeze/test locking is blocked until reconciled.")
            except Exception as exc:
                st.error(f"Could not verify frozen codebook: {exc}")
        else:
            st.info("Codebook has not yet been frozen to disk. Freeze it before locking an external test set.")
        if st.button("Freeze codebook v1.0", key="ng_freeze_codebook", disabled=frozen):
            try:
                with codebook_path.open("xb") as f:
                    f.write(_codebook_bytes())
                st.success("Codebook frozen. The file is now protected against overwrite by this app.")
                st.rerun()
            except FileExistsError:
                st.error("A codebook file already exists; no overwrite performed.")
            except Exception as exc:
                st.error(f"Could not freeze codebook: {exc}")
        st.download_button("Download codebook JSON", data=_codebook_bytes(), file_name=CODEBOOK_FILE, mime="application/json")
        st.download_button("Download codebook SHA-256", data=_codebook_hash()+"  "+CODEBOOK_FILE+"\n", file_name=CODEBOOK_FILE+".sha256", mime="text/plain")
        st.markdown("#### Co-design and positionality record")
        st.write("Lived-experience review is a required governance step, not a checkbox that software can complete. Record reviewer role (without sensitive details), date, recommendations, response, compensation/consent process, and unresolved disagreements outside the public corpus.")
        co_design = st.text_area("Co-design review log (non-identifying summary)", key="ng_codesign_log", height=120)
        if st.button("Save co-design log for this session", key="ng_save_codesign"):
            st.session_state["ng_codesign_saved"] = bool(co_design.strip())
            st.session_state["ng_codesign_text"] = co_design.strip()
            st.success("Saved to this session only. Export it for durable project records.")
        if st.session_state.get("ng_codesign_saved"):
            st.download_button("Export co-design log", data=st.session_state.get("ng_codesign_text", ""), file_name="lived_experience_codesign_log.txt", mime="text/plain")

        st.markdown("#### Sampling, training and ethics protocol")
        with st.expander("Document the research protocol", expanded=False):
            sampling_frame = st.text_area("Sampling frame and source universe", key="ng_protocol_sampling_frame", height=80)
            sampling_dates = st.text_input("Sampling date range", key="ng_protocol_dates", placeholder="e.g. 1 Jan–31 Mar 2027")
            inclusion = st.text_area("Inclusion criteria", key="ng_protocol_inclusion", height=70)
            exclusion = st.text_area("Exclusion criteria", key="ng_protocol_exclusion", height=70)
            annotator_training = st.text_area("Annotator training and calibration", key="ng_protocol_training", height=70)
            positionality = st.text_area("Non-identifying annotator / advisory positionality note", key="ng_protocol_positionality", height=70)
            ethics_status = st.selectbox("Ethics review status", ["Not started", "Under review", "Approved", "Documented exemption / not required"], key="ng_protocol_ethics")
            consent_plan = st.text_area("Consent, privacy and data-handling plan", key="ng_protocol_consent", height=70)
            if st.button("Save protocol record for this session", key="ng_protocol_save"):
                protocol = {"sampling_frame":sampling_frame.strip(),"sampling_dates":sampling_dates.strip(),
                            "inclusion_criteria":inclusion.strip(),"exclusion_criteria":exclusion.strip(),
                            "annotator_training":annotator_training.strip(),"positionality":positionality.strip(),
                            "ethics_status":ethics_status,"consent_privacy_plan":consent_plan.strip(),
                            "saved_at_utc":datetime.utcnow().replace(microsecond=0).isoformat()+"Z"}
                required_protocol = [protocol[k] for k in ["sampling_frame","sampling_dates","inclusion_criteria","exclusion_criteria","annotator_training","consent_privacy_plan"]]
                if not all(required_protocol):
                    st.error("Sampling frame, date range, inclusion/exclusion criteria, annotator training, and consent/privacy plan are required before the protocol can be marked documented.")
                else:
                    st.session_state["ng_protocol_record"] = protocol
                    st.success("Protocol record saved to this session. Export it for durable, version-controlled project records.")
            if st.session_state.get("ng_protocol_record"):
                protocol = st.session_state["ng_protocol_record"]
                st.json(protocol)
                st.download_button("Export research protocol JSON", data=json.dumps(protocol,ensure_ascii=False,indent=2), file_name="neurometric_research_protocol.json", mime="application/json")

    with tabs[1]:
        st.markdown("### Independent human annotation upload")
        st.caption("Required long format: item_id, annotator_id, label, construct, source_id, language, text, codebook_version. One label per item × annotator × construct. v1.0 accepts construct=stigma_presence and labels present/absent/unclear only.")
        st.info("Pilot target: 150–300 units, ≥2 independent blind annotators. Calculate reliability before adjudication. Main round: stratified sample and 20–30% double coding.")
        up = st.file_uploader("Upload independent human annotations (CSV)", type=["csv"], key="ng_reliability_csv_v9")
        if up is not None:
            st.session_state["ng_reliability_alpha"] = None
            st.session_state["ng_reliability_alpha_ci"] = (None, None)
            st.session_state["ng_reliability_kappa"] = None
            st.session_state["ng_reliability_ac1"] = None
            st.session_state["ng_reliability_report_ready"] = False
            try:
                raw_df = pd.read_csv(io.BytesIO(up.getvalue()), keep_default_na=True)
                dat = validate_annotation_upload(raw_df)
                versions = sorted(dat.codebook_version.unique())
                st.success(f"Schema accepted · codebook {versions[0]} · {dat.source_id.nunique()} sources · {dat.item_id.nunique()} unique units")
                st.session_state["ng_development_source_ids"] = sorted(dat.source_id.astype(str).unique().tolist())
                st.warning("The app can validate file structure, not prove annotator independence, blinding, sampling quality, or lived-experience involvement. Those remain documented human-governance responsibilities.")
                blind_attested = st.checkbox("I confirm annotators coded independently and were blind to each other’s labels and model predictions.", key="ng_blind_attested_v91")
                independent_attested = st.checkbox("I confirm these are independent human annotators, not AI-generated or jointly negotiated labels.", key="ng_independent_attested_v91")
                st.session_state["ng_blind_attested"] = bool(blind_attested)
                st.session_state["ng_independent_attested"] = bool(independent_attested)
                if not (blind_attested and independent_attested):
                    st.warning("Agreement coefficients can still be inspected, but must not be described as independent inter-annotator reliability until both conditions are documented.")
                constructs = sorted(dat.construct.astype(str).unique())
                selected_construct = st.selectbox("Construct", constructs, key="ng_construct_v9")
                sub = dat[dat.construct.astype(str) == selected_construct].copy()
                wide = sub.pivot(index="item_id", columns="annotator_id", values="label")
                coders = list(wide.columns)
                a1, a2 = st.columns(2)
                coder_a = a1.selectbox("Annotator A", coders, key="ng_coder_a_v9")
                coder_b = a2.selectbox("Annotator B", [c for c in coders if c != coder_a], key="ng_coder_b_v9")
                pair = wide[[coder_a, coder_b]].dropna()
                overlap = len(pair)
                st.session_state["ng_human_data_loaded"] = True
                st.session_state["ng_human_n"] = int(len(sub))
                st.session_state["ng_human_annotators"] = int(sub.annotator_id.nunique())
                st.session_state["ng_human_overlap"] = int(overlap)
                st.session_state["ng_human_sources"] = int(sub.source_id.nunique()) if "source_id" in sub else 0
                if overlap < 2:
                    st.error("At least two overlapping coded items are required for pairwise reliability.")
                else:
                    kappa = cohens_kappa(pair[coder_a], pair[coder_b]).get("kappa")
                    ac1 = gwet_ac1_nominal(pair[coder_a], pair[coder_b])
                    _source_by_item = sub.drop_duplicates("item_id").set_index("item_id")["source_id"]
                    _pair_groups = pair.index.to_series().map(_source_by_item).to_numpy()
                    k_ci = bootstrap_agreement_ci(pair[coder_a], pair[coder_b], "kappa", groups=_pair_groups)
                    a_ci = bootstrap_agreement_ci(pair[coder_a], pair[coder_b], "ac1", groups=_pair_groups)
                    # Multi-rater alpha on all annotators, preserving missingness.
                    categories = sorted(set(sub.label.astype(str)))
                    catmap = {v:i for i,v in enumerate(categories)}
                    matrix = wide.apply(lambda col: col.map(catmap)).to_numpy(dtype=float)
                    alpha = krippendorff_alpha_nominal(matrix)
                    _alpha_groups = wide.index.to_series().map(_source_by_item)
                    alpha_ci = bootstrap_alpha_ci(wide, groups=_alpha_groups)
                    n_units = int(sub.item_id.nunique())
                    double_coded_pct = 100.0 * overlap / n_units if n_units else 0.0
                    m1,m2,m3,m4 = st.columns(4)
                    m1.metric("Overlapping items", overlap)
                    m2.metric("Cohen's κ", "—" if kappa is None else f"{kappa:.3f}")
                    m3.metric("Gwet's AC1", "—" if ac1 is None else f"{ac1:.3f}")
                    m4.metric("Krippendorff's α", "—" if alpha is None else f"{alpha:.3f}")
                    st.write("Cohen κ 95% source-cluster bootstrap CI:", "Not estimable" if k_ci[0] is None else f"{k_ci[0]:.3f}–{k_ci[1]:.3f}")
                    st.write("AC1 95% source-cluster bootstrap CI:", "Not estimable" if a_ci[0] is None else f"{a_ci[0]:.3f}–{a_ci[1]:.3f}")
                    st.write("Krippendorff α 95% source-cluster bootstrap CI:", "Not estimable" if alpha_ci[0] is None else f"{alpha_ci[0]:.3f}–{alpha_ci[1]:.3f}")
                    st.write("Exact pairwise agreement:", f"{(pair[coder_a] == pair[coder_b]).mean():.3f}")
                    st.write("Double-coded share for selected pair:", f"{double_coded_pct:.1f}% ({overlap}/{n_units} unique units)")
                    st.caption("Interpretation convention: α ≥ .800 supports reliable conclusions; .667–.799 supports tentative conclusions only; < .667 is insufficient for firm conclusions. These are conventions, not substitutes for construct validity.")
                    st.markdown("#### Category-level agreement / confusion")
                    st.dataframe(_category_reliability(pair[[coder_a,coder_b]]), hide_index=True, use_container_width=True)
                    st.markdown("#### Pairwise confusion matrix")
                    st.dataframe(pd.crosstab(pair[coder_a], pair[coder_b], rownames=[coder_a], colnames=[coder_b], dropna=False), use_container_width=True)
                    st.markdown("#### Disagreements for post-coding adjudication")
                    metadata = sub[[c for c in ["item_id","source_id","language","text"] if c in sub.columns]].drop_duplicates("item_id")
                    disagreements = _disagreement_export(wide, metadata)
                    st.metric("Items requiring adjudication", len(disagreements))
                    st.dataframe(disagreements, hide_index=True, use_container_width=True)
                    st.download_button("Export disagreement / adjudication log", data=disagreements.to_csv(index=False).encode("utf-8"), file_name="neurometric_disagreement_adjudication_log.csv", mime="text/csv")
                    if len(disagreements):
                        adjud_up = st.file_uploader("Upload completed adjudication log", type=["csv"], key="ng_adjudication_upload_v91")
                        if adjud_up is not None:
                            try:
                                adjud = _validate_adjudication_upload(pd.read_csv(io.BytesIO(adjud_up.getvalue()), keep_default_na=True), disagreements.item_id.astype(str))
                                st.success(f"Adjudication log accepted · {len(adjud)} disagreements resolved. Original independent labels remain unchanged.")
                                st.dataframe(adjud, hide_index=True, use_container_width=True)
                                st.download_button("Download validated adjudication log", data=adjud.to_csv(index=False).encode("utf-8"), file_name="neurometric_adjudication_log_validated.csv", mime="text/csv")
                            except Exception as adjud_exc:
                                st.error(f"Adjudication log rejected: {adjud_exc}")
                    report_payload = {"construct":selected_construct,"n_unique_units":n_units,"n_overlap_pair":overlap,"double_coded_share_pair":double_coded_pct/100,"annotators":coders,"cohens_kappa":kappa,"kappa_ci_95":k_ci,"gwet_ac1":ac1,"ac1_ci_95":a_ci,"krippendorff_alpha_nominal":alpha,"alpha_ci_95":alpha_ci,"exact_agreement":float((pair[coder_a] == pair[coder_b]).mean()),"category_level_table":_category_reliability(pair[[coder_a,coder_b]]).to_dict("records"),"codebook_version":CODEBOOK_VERSION,"codebook_sha256":_codebook_hash(),"unit_of_analysis":STIGMA_CODEBOOK["unit_of_analysis"],"adjudication":"must occur after independent coding and reliability","source_count":int(sub.source_id.nunique()),"language_counts":sub.language.value_counts().to_dict(),"independent_annotators_attested":bool(st.session_state.get("ng_independent_attested",False)),"blind_coding_attested":bool(st.session_state.get("ng_blind_attested",False))}
                    st.download_button("Export reliability report", data=json.dumps(report_payload, ensure_ascii=False, indent=2), file_name="neurometric_reliability_report.json", mime="application/json")
                    st.session_state["ng_reliability_alpha"] = alpha
                    st.session_state["ng_reliability_alpha_ci"] = alpha_ci
                    st.session_state["ng_reliability_kappa"] = kappa
                    st.session_state["ng_reliability_ac1"] = ac1
                    st.session_state["ng_reliability_report_ready"] = True
            except Exception as exc:
                st.session_state["ng_human_data_loaded"] = False
                st.session_state["ng_reliability_alpha"] = None
                st.session_state["ng_reliability_report_ready"] = False
                st.error(f"Annotation upload rejected: {exc}")
        else:
            st.session_state["ng_human_data_loaded"] = False
            st.session_state["ng_reliability_alpha"] = None
            st.session_state["ng_reliability_report_ready"] = False
            st.info("No human annotation file uploaded. Reliability statistics are not available and are not inferred from software fixtures.")

    with tabs[2]:
        st.markdown("### Source-level external test registry (local lock; not tamper-proof)")
        st.caption("Required columns: item_id, text, label, source_id, language, codebook_version, annotator_count, adjudication_status. Minimum five independent sources; at least two human annotations per item; final labels must be adjudicated or explicitly have no disagreement.")
        registry = _load_locked_registry()
        data_path, registry_path = _locked_paths()
        if registry:
            st.success(f"Locked test set registered · {registry.get('n_units','?')} units · {registry.get('n_sources','?')} sources · locked {registry.get('locked_at_utc','unknown')}")
            st.code(f"SHA-256: {registry.get('sha256','unavailable')}\nCodebook SHA-256: {registry.get('codebook_sha256','unavailable')}")
            if registry.get("evaluation_consumed"):
                st.warning("One-time evaluation has already been consumed. No repeat evaluation or tuning is allowed.")
                st.json(registry.get("evaluation_report"))
            else:
                st.info("Locked test is available for one evaluation only. The app will record the result and block subsequent runs.")
                if st.button("Run one-time rule-engine evaluation", key="ng_eval_locked", disabled=not (data_path.exists() and registry.get("locked"))):
                    try:
                        report_json, _ = _evaluate_locked_test_once()
                        st.success("One-time evaluation completed and recorded. The locked set is now consumed.")
                        st.json(report_json)
                        st.download_button("Download locked test evaluation", data=json.dumps(report_json, ensure_ascii=False, indent=2), file_name="neurometric_locked_test_evaluation.json", mime="application/json")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Evaluation blocked: {exc}")
            st.caption("The app enforces a local one-time lock with hashes. This does not prevent a repository owner or host administrator from replacing both files; hosted filesystems may also be ephemeral. Preserve the manifest and dataset in controlled, read-only external storage before claiming an immutable benchmark.")
        else:
            st.warning("No locked external test set exists. Performance reporting is disabled until a codebook is frozen and a source-level labelled set is locked.")
            codebook_path = _data_dir() / CODEBOOK_FILE
            dev_sources = st.session_state.get("ng_development_source_ids", [])
            if dev_sources:
                st.info(f"Development source registry loaded · {len(dev_sources)} source IDs. Locked test sources will be checked for zero overlap.")
            else:
                st.warning("Upload the development annotation corpus in the Human annotation tab first. The external test cannot be locked without a development-source registry.")
            lock_independent = st.checkbox("I attest that every test item has at least two independent human annotations.", key="ng_lock_independent_v91")
            lock_blind = st.checkbox("I attest that test annotators were blind to model predictions and to one another’s labels.", key="ng_lock_blind_v91")
            lock_up = st.file_uploader("Upload proposed locked test CSV", type=["csv"], key="ng_locked_test_upload")
            if lock_up is not None:
                try:
                    candidate = pd.read_csv(io.BytesIO(lock_up.getvalue()), keep_default_na=True)
                    st.write(f"Candidate: {len(candidate)} rows · columns: {', '.join(candidate.columns)}")
                    if st.button("Register locked test set (local app storage)", key="ng_lock_test_btn", disabled=not (codebook_path.exists() and dev_sources and lock_independent and lock_blind)):
                        manifest = _lock_test_set(candidate, _codebook_hash(), development_source_ids=dev_sources,
                                                  attestations={"independent_annotators":lock_independent,"blind_coding":lock_blind})
                        st.success("Test set registered locally. The app blocks overwrite and repeat evaluation in this deployment, but this is not an externally immutable or tamper-proof benchmark. Export the manifest and preserve the dataset in controlled read-only storage.")
                        st.json(manifest)
                        st.rerun()
                except Exception as exc:
                    st.error(f"Test-set lock rejected: {exc}")
            if not codebook_path.exists():
                st.info("Freeze the codebook in the first tab before locking the external test set.")

    with tabs[3]:
        st.markdown("### Crisis-language layer — independent from stigma")
        st.write("Every crisis review path delegates to the same assess_crisis() engine. The output describes textual framing only; it is not clinical risk, diagnosis, imminence, or triage.")
        sample = st.text_area("Text for crisis rule inspection", key="ng_crisis_text_v9")
        if st.button("Inspect with unified crisis engine", key="ng_crisis_inspect_v9"):
            result = crisis_review_tier(sample)
            st.write("Textual review tier:", result["tier"])
            st.write("Rule-set:", result["rule_id"])
            st.json(result["engine_result"])
        st.error("No rule match does not mean no risk. The rule engine cannot interpret all indirect, idiomatic, quoted, ironic, historical, or Azerbaijani dialect expressions. Human review and a false-negative audit are required before any deployment in a safety-sensitive context.")
        st.markdown("#### Crisis resource provenance")
        st.dataframe(pd.DataFrame([{ "Country":country, "Resource":r.get("name"), "Number":r.get("number"), "Status":r.get("status"), "Last operator verification":r.get("last_verified"), "Caveat":r.get("note")} for country, rows in CRISIS_RESOURCES.items() if isinstance(rows,list) for r in rows]), hide_index=True, use_container_width=True)
        st.caption(CRISIS_RESOURCES.get("policy", ""))

    with tabs[4]:
        st.markdown("### Evidence master registry — single displayed source of truth")
        # Legacy library items remain in EVIDENCE_MASTER as U until individually migrated.
        rows = []
        for e in EVIDENCE_MASTER:
            rows.append({"Study":f"{e.get('authors') or 'Unknown authors'} ({e.get('year') or 'n.d.'})",
                         "Status":e.get("status","U"),
                         "Verification level":e.get("verification_level", "Dossier status inherited; not independently re-audited in v9.3"),
                         "Design":e.get("design"), "N":e.get("n"),
                         "Key result":json.dumps(e.get("key_results"), ensure_ascii=False)[:500],
                         "Limitations":e.get("limitations") or "No limitation recorded — source review required.",
                         "Source":e.get("source_url") or e.get("url") or "Unavailable"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("V/P/U records preserve the status supplied in the evidence dossier. V does not mean this code update independently re-audited the primary article. Legacy EVIDENCE_LIBRARY entries remain U until migrated and checked.")
        st.download_button("Download complete evidence master", data=json.dumps(EVIDENCE_MASTER, ensure_ascii=False, indent=2), file_name="neurometric_evidence_registry.json", mime="application/json")

    with tabs[5]:
        st.markdown("### Azerbaijani / low-resource validity")
        st.error("No independently human-annotated Azerbaijani stigma/crisis gold-standard corpus is currently registered in this project. English benchmark scores must not be transferred to Azerbaijani.")
        st.markdown("**What existing resources can and cannot do**")
        st.write("DOLLMA, Azerbaijani RoBERTa variants, and cognitive-distortion resources may support language processing or pretraining exploration. They are not stigma/crisis gold standards unless their labels, sampling frame, annotation protocol, and target construct explicitly match this project.")
        st.markdown("**Required local corpus plan**")
        st.markdown("1. Define a documented Azerbaijani media sampling frame and date range.\n2. Include language variation, spelling variants, code-switching, dialect and source diversity.\n3. Obtain at least two independent native-speaker annotations using the frozen codebook.\n4. Include lived-experience and local social-science review of difficult cases.\n5. Report category-level reliability and false-negative review, especially for crisis language.\n6. Keep source-level external test material locked and separate from development.")
        st.caption("No language resource is linked here as a performance claim. Add only primary, verifiable resource records with documented task and dataset properties.")

    with tabs[6]:
        human_ready = bool(st.session_state.get("ng_human_data_loaded")) and st.session_state.get("ng_human_annotators",0) >= 2
        overlap_ready = st.session_state.get("ng_human_overlap",0) >= 150
        alpha_live = st.session_state.get("ng_reliability_alpha")
        reliability_status = ("Not measured" if alpha_live is None else
                              ("Descriptive agreement only — independence/blinding not attested" if not (st.session_state.get("ng_independent_attested") and st.session_state.get("ng_blind_attested")) else
                               "Meets ≥.800 convention" if alpha_live >= .800 else
                               "Tentative only (.667–.799)" if alpha_live >= .667 else
                               "Below .667 convention"))
        locked = _load_locked_registry()
        locked_ready = bool(locked and locked.get("locked"))
        protocol_record = st.session_state.get("ng_protocol_record", {})
        protocol_ready = bool(protocol_record.get("sampling_frame") and protocol_record.get("sampling_dates") and protocol_record.get("inclusion_criteria") and protocol_record.get("exclusion_criteria") and protocol_record.get("annotator_training") and protocol_record.get("consent_privacy_plan"))
        ethics_ready = protocol_record.get("ethics_status") in {"Approved", "Documented exemption / not required"}
        eval_ready = bool(locked and locked.get("evaluation_consumed") and locked.get("evaluation_report"))
        cb_path = _data_dir() / CODEBOOK_FILE
        codebook_ready = cb_path.exists() and hashlib.sha256(cb_path.read_bytes()).hexdigest() == _codebook_hash()
        gates = [
            ("Codebook governance", "Versioned definitions, decision tree, exemplars and hash", "Ready" if codebook_ready else "Not frozen"),
            ("Independent annotation", "At least two independent annotators; blind coding", "Uploaded in session" if human_ready else "Not supplied"),
            ("Pilot double-coding", "150–300 overlapping units; reliability before adjudication", "Pilot overlap available" if overlap_ready else "Not demonstrated"),
            ("Reliability", "κ, AC1, α, bootstrap CIs, category breakdown and disagreement log", reliability_status),
            ("Locked external test", "Source-level labels frozen; immutable manifest; zero overlap with development sources", "Locked; 0 source overlap" if locked_ready and locked.get("source_overlap_count")==0 else "Not established"),
            ("One-time performance", "Rule-based engine evaluated once on locked test only", "Recorded" if eval_ready else "Not evaluated"),
            ("Azerbaijani validity", "Native-speaker gold standard and dialect coverage", "Not established"),
            ("Crisis safety", "Unified engine, human false-negative audit, verified resources", "Partial infrastructure; audit pending"),
            ("Lived-experience co-design", "Documented advisory review and response log", "Session log saved" if st.session_state.get("ng_codesign_saved") else "Not documented"),
            ("Sampling protocol", "Frame, date range, inclusion/exclusion, training, positionality and consent plan", "Protocol documented in session" if protocol_ready else "Not documented"),
            ("Ethics review", "Approval or documented exemption before real-world data collection", "Recorded: " + str(protocol_record.get("ethics_status")) if ethics_ready else str(protocol_record.get("ethics_status", "Not documented"))),
        ]
        st.dataframe(pd.DataFrame(gates, columns=["Gate","Requirement","Live status"]), hide_index=True, use_container_width=True)
        st.caption("Infrastructure-ready and empirically validated are different states. The dashboard never marks empirical validity as complete merely because tools exist.")
        st.metric("Empirically validated", "No", help="Requires real human-labelled data, reliability, source-level locked evaluation, and local construct validation.")


# =============================================================================
# 23. SIDEBAR + ROUTER
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div style="padding:.5rem 0 1.2rem 0;"><div class="kicker">THE NEUROMETRIC GAZE</div>'
        '<div style="font-family:Cormorant Garamond,serif;font-size:1.15rem;margin-top:.3rem;">'
        'Beyond the Unheard</div>'
        f'<div style="color:#8EB6B0;font-size:.72rem;margin-top:.3rem;">'
        f'Research Edition · v{APP_VERSION}</div>'
        f'<div style="color:#8EB6B0;font-size:.72rem;margin-top:.2rem;">Created by {esc(AUTHOR_NAME)}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    section = st.radio("Navigation", SECTIONS, key="current_section",
                        label_visibility="collapsed")
    st.markdown("---")
    st.button("↺ Reset session", on_click=reset_session,
              help="Deletes every story and answer held in this session.", **STRETCH)
    st.markdown(
        '<div style="font-size:.7rem;color:#777;line-height:1.7;margin-top:.8rem;">'
        f'<strong>Creator:</strong> {esc(AUTHOR_NAME)}<br>'
        '<strong>Status:</strong> Prototype<br>'
        '<strong>Real participant data:</strong> None collected by this project yet<br>'
        f'<strong>Updated:</strong> {datetime.now().strftime("%d %b %Y")}<br>'
        '<strong>License:</strong> CC-BY-NC-4.0</div>',
        unsafe_allow_html=True,
    )

if st.session_state.get("flash"):
    st.success(st.session_state["flash"])
    st.session_state["flash"] = None

ROUTES = {
    SECTIONS[0]: render_home,
    SECTIONS[1]: render_story_builder,
    SECTIONS[2]: render_quiz,
    SECTIONS[3]: render_media_coding,
    SECTIONS[4]: render_story_library,
    SECTIONS[5]: render_intervention_simulator,
    SECTIONS[6]: render_global_pulse,
    SECTIONS[7]: render_evidence_library,
    SECTIONS[8]: render_research_lab,
    SECTIONS[9]: render_media_observatory,
    SECTIONS[10]: render_validation_protocol,
    SECTIONS[11]: render_global_framework,
    SECTIONS[12]: render_ethics,
    SECTIONS[16]: render_evidence_lived_experience,
}
register(ROUTES, SECTIONS)

ROUTES[section]()
