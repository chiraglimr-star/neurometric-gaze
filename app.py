"""
THE NEUROMETRIC GAZE — Beyond the Unheard  (v3.2 · Created by Agil Chiragli)
==============================================================================
Global Mental Health Storytelling, Research & Awareness Platform.

v3.2 — transparent, context-aware research prototype:
  • Sentence-level context and stance heuristics (English + Azerbaijani)
  • Extended PII detection: email, phone, social handle, postal address
  • Crisis phrases trigger resource display AND disable sharing
  • Cronbach's α with bootstrap CI; McDonald's ω withheld until a factor model is specified
  • Cross-country data triggers automatic measurement-invariance warning
  • Session TTL: 30 minutes of inactivity clears sensitive data
  • Artifacts persisted to ./artifacts/ AND downloadable
  • Deterministic synthetic data (fixed seed)
  • All statistical claims reported as N + effect size + 95% CI + p
  • Streamlit ≥ 1.47 and < 1.47 both supported (radio, width)
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
import pathlib
import re
import time
import warnings
from collections import Counter
from datetime import datetime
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
    "ivory": "#F5F2EB", "navy": "#14243A", "teal": "#5C8581",
    "amber": "#D6A56C", "muted": "#EBE6DC", "danger": "#B85450",
}
APP_VERSION = "4.0"
AUTHOR_NAME = "Agil Chiragli"
SYNTHETIC_SEED = 20260218
SESSION_TTL_SECONDS = 1800  # 30 minutes of inactivity
ARTIFACT_DIR = pathlib.Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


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
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&display=swap');
    .stApp { background-color:#F5F2EB; color:#14243A; font-family:'Inter',-apple-system,sans-serif; }
    .block-container { padding-top:2rem; padding-bottom:4rem; max-width:1280px; }
    h1,h2,h3,h4 { font-family:'Instrument Serif',Georgia,serif; color:#14243A; font-weight:400; letter-spacing:-0.3px; }
    h1 { font-size:3rem; line-height:1.07; margin-bottom:.4rem; }
    h2 { font-size:2rem; line-height:1.15; }
    h3 { font-size:1.4rem; line-height:1.25; }
    p, li, label, .stMarkdown { color:#1E314B; }
    [data-testid="stSidebar"] { background-color:#ECE7DC; border-right:1px solid rgba(20,36,58,.14); }
    div[data-testid="stMetric"] { background:#FFF; border:1px solid rgba(20,36,58,.13); border-top:3px solid #5C8581; padding:15px 18px; border-radius:10px; }
    div[data-testid="stMetric"] label { color:#485C76 !important; font-size:.82rem !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#14243A !important; font-weight:600 !important; }
    .kicker { text-transform:uppercase; letter-spacing:.14em; font-size:.76rem; font-weight:700; color:#5C8581; margin-bottom:.35rem; }
    .card-amber, .card-teal { background:#FFF; border:1px solid rgba(20,36,58,.13); border-radius:10px; padding:1.2rem 1.4rem; margin-bottom:1rem; }
    .card-amber { border-left:4px solid #D6A56C; }
    .card-teal  { border-left:4px solid #5C8581; }
    .pull-quote { background:#EFECE4; border-left:4px solid #14243A; padding:1rem 1.3rem; border-radius:0 8px 8px 0; font-style:italic; color:#14243A; margin:.9rem 0 1.1rem; font-family:'Instrument Serif',serif; font-size:1.15rem; }
    .tag-teal, .tag-amber { display:inline-block; color:#14243A; border-radius:999px; padding:.18rem .65rem; font-size:.74rem; font-weight:600; margin-right:.35rem; margin-bottom:.35rem; }
    .tag-teal  { background:rgba(92,133,129,.15); border:1px solid rgba(92,133,129,.38); }
    .tag-amber { background:rgba(214,165,108,.24); border:1px solid rgba(214,165,108,.58); }
    .info-box, .danger-box, .success-box { padding:.95rem 1.25rem; border-radius:8px; margin:1rem 0; font-size:.93rem; line-height:1.6; }
    .info-box    { background:#EBE6DC; border-left:4px solid #D6A56C; }
    .danger-box  { background:#F8E5E3; border-left:4px solid #B85450; }
    .success-box { background:#E6F0EE; border-left:4px solid #5C8581; }
    .xai-box { background:#F0F3F7; border:1px solid rgba(20,36,58,.15); border-radius:8px; padding:.9rem 1.1rem; margin:.7rem 0; font-family:'Courier New',monospace; font-size:.85rem; line-height:1.55; color:#14243A; word-break:break-all; }
    .hero { text-align:center; padding:3rem 1rem 2.5rem; border-bottom:1px solid #EBE6DC; margin-bottom:2rem; }
    .hero-kicker { color:#5C8581; letter-spacing:.3em; font-size:.72rem; font-weight:600; }
    .hero-title { font-family:'Instrument Serif',serif; font-size:4rem; line-height:1.05; margin:1rem 0; color:#14243A; }
    .hero-sub { font-size:1.1rem; color:#5C8581; max-width:720px; margin:0 auto; line-height:1.6; }
    .story-card { background:#FFF; border-left:4px solid #5C8581; border-radius:10px; padding:1.3rem 1.5rem; margin-bottom:1rem; box-shadow:0 2px 8px rgba(20,36,58,.04); }
    .story-card.amber { border-left-color:#D6A56C; }
    .stButton > button { background-color:#14243A; color:#F5F2EB; border:none; border-radius:8px; padding:.5rem 1.3rem; font-weight:500; }
    .stButton > button:hover { background-color:#5C8581; color:#fff; }
    hr { border-color:#EBE6DC; }
    #MainMenu, footer { visibility:hidden; }
    header[data-testid="stHeader"] { background:transparent; }
    </style>
    """,
    unsafe_allow_html=True,
)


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

# v4.0 modules
SECTIONS += ["14 · NLP Benchmark", "15 · Survey Design"]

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
    {"code": "ATMHPS-AZ", "name": "Attitudes Towards Mental Health Problems Scale (Azerbaijani)", "items": 35, "factors": 7,
     "measures": "Regional adaptation example — Azerbaijani context",
     "source": "Shahhuseynbayova et al. (2026)", "status": "OSF PREPRINT — verify before use"},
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
     "meta": "Systematic review · 97 RCTs · 43,852 participants",
     "level": "high",
     "key_finding": "Across 97 RCTs, interventions showed short-term improvements in stigma-related outcomes; social-contact approaches had greater effects on stigma-related behaviours than educational approaches."},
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
     "meta": "Two RCTs · N = 1,532",
     "level": "high",
     "key_finding": "Cohen's d = 0.31–0.76 (Study 1) and 0.13–0.47 (Study 2)."},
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
LEVEL_COLOR = {"high": "#5C8581", "med": "#D6A56C"}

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

def cronbach_alpha(df_items: pd.DataFrame) -> Tuple[Optional[float], int, int]:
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


def sha256_text(text: str) -> str:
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


def save_artifact(name: str, payload: Dict[str, Any], raw: str) -> pathlib.Path:
    artifact = build_artifact_report(name, payload, raw)
    path = ARTIFACT_DIR / f"{name}_{artifact['generated_at'].replace(':', '-')}.json"
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False))
    return path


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
        "<br><strong>Azərbaycan:</strong> 112 (təcili yardım), 103 (təcili tibbi yardım)<br>"
        "<strong>Türkiye:</strong> 112<br>"
        "<strong>International:</strong> "
        '<a href="https://findahelpline.com" target="_blank" style="color:#B85450;">findahelpline.com</a>'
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


def detect_pii(text: str) -> List[str]:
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


def detect_crisis(text: str) -> bool:
    t = norm_text(text)
    return any(p in t for p in CRISIS_PHRASES)



def _sentence_spans(text: str) -> List[Tuple[int, int, str]]:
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


def analyze_story_text(text: str) -> Dict[str, Any]:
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
from nm_core import analyze_story_text, detect_pii, detect_crisis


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
            <div class="hero-title">What remains<br>unheard?</div>
            <p class="hero-sub">
                Mental health is not only a medical issue. It is also a human story —
                of silence, fear, hope, and the courage to speak.
            </p>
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

def render_story_builder() -> None:
    section_header(
        "INTERACTIVE · ANONYMOUS · SESSION-ONLY",
        "Write Your Story",
        "English and Azerbaijani keyword-based exploration. Raw story text stays in session memory; the report is downloadable, not auto-saved.",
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
    if draft.strip() and detect_crisis(draft):
        crisis_notice()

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
                st.session_state["last_story_analysis"] = analyze_story_text(draft)
                st.session_state["last_story_text"] = draft
    with col_b:
        st.button("🗑 Clear", on_click=clear_story, **STRETCH)

    analysis = st.session_state.get("last_story_analysis")
    if analysis is None:
        return

    st.divider()
    st.markdown("### 📊 Analysis result")
    if analysis.get("crisis"):
        crisis_notice()
    info_box(
        "This is a <strong>transparent rule-based heuristic</strong>, not a validated NLP or clinical tool. "
        "English coverage is broader than the current Azerbaijani phrase dictionary. It separates stigma mentions "
        "from apparent author stance, but may still miss context, quotation, sarcasm, complex negation and language "
        "variation. Human review is required."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words", analysis["n_words"])
    c2.metric("Sentences", analysis["n_sentences"])
    c3.metric("Lexical tone", analysis["tone"], f"lexicon balance: {analysis['tone_score']}", delta_color="off")
    c4.metric("Themes detected", len(analysis["themes"]))

    st.markdown("#### Stigma and author stance")
    s1, s2 = st.columns(2)
    s1.metric("Stigma expression detected", "Yes" if analysis.get("stigma_present") else "No explicit cue")
    s2.metric("Apparent author stance (heuristic)", analysis.get("author_stance", "Not assessed"))
    st.caption("Stigma presence describes language in the text; it does not mean the author endorses that language.")
    info_box(f"<strong>Rule-based stigma interpretation:</strong> {esc(analysis.get('stigma_direction', 'Not assessed'))}")

    # XAI
    st.markdown("#### 🔬 XAI evidence trace")
    method_note(
        "Each theme is triggered by exact keyword matches. Every matched keyword and its count "
        "is shown below. Negation (4 tokens before / 2 after, same sentence) is applied to stigma terms and to the Hope/Recovery theme."
    )
    if analysis["theme_evidence"]:
        for theme, ev in analysis["theme_evidence"].items():
            st.markdown(
                f'<div class="card-teal">'
                f'<span class="tag-teal">{esc(theme)}</span>'
                f'<span class="tag-amber">{analysis["themes"][theme]} hit(s)</span>'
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

    if analysis["themes"]:
        theme_df = pd.DataFrame(
            [{"Theme": k, "Hits": v}
             for k, v in sorted(analysis["themes"].items(), key=lambda x: -x[1])]
        )
        fig = px.bar(theme_df, x="Hits", y="Theme", orientation="h", color="Hits",
                     color_continuous_scale=["#EBE6DC", "#5C8581", "#14243A"], text="Hits")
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
                  color_discrete_map={"Positive words": "#5C8581", "Negative words": "#B85450",
                                       "Other words": "#EBE6DC"})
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
            ref = next((r for r in EVIDENCE_LIBRARY if r["n"] == rid), None)
            if ref:
                st.markdown(
                    f'<div class="card-teal">'
                    f'<div class="kicker">Source #{ref["n"]} · {esc(LEVEL_LABEL[ref["level"]])}</div>'
                    f'<strong>{esc(ref["title"])}</strong><br>'
                    f'<span style="color:#5C8581;font-size:.86rem;">'
                    f'{esc(ref["authors"])} ({ref["year"]}) · {esc(ref["meta"])}</span>'
                    f'<p style="margin-top:.6rem;">{esc(ref["key_finding"])}</p></div>',
                    unsafe_allow_html=True,
                )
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
        st.warning("Sharing is disabled because the text contains crisis-related content.")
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
        f'<div style="font-family:Instrument Serif,serif;font-size:1.5rem;margin-top:.6rem;'
        f'line-height:1.4;">{esc(hl["title"])}</div>'
        f'<div style="color:#5C8581;font-size:.82rem;margin-top:.5rem;">{esc(hl["source"])}</div></div>',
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
            f'<div style="color:#5C8581;font-size:.8rem;margin-top:.6rem;">'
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
        fig.add_trace(go.Bar(name="T1 (after)", x=INT_LABELS, y=av, marker_color="#5C8581"))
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
                     color_continuous_scale=["#EBE6DC", "#5C8581", "#14243A"])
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
                      color_continuous_scale=["#EBE6DC", "#5C8581", "#14243A"])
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
    section_header("12 GLOBAL SOURCES", "Evidence Library",
                   "Key sources anchoring the platform's methodology.")
    info_box("Entries are labelled by evidence design (reviews, trials, content analyses, co-design studies, instruments and preprints). "
             "<strong>Verify every citation before citing.</strong>")

    opts = ["All", LEVEL_LABEL["high"], LEVEL_LABEL["med"]]
    pick = st.radio("Evidence level", opts, horizontal=True, key="evidence_filter")
    query = st.text_input("Search title / finding", key="evidence_query",
                           placeholder="e.g. storytelling, video, Azerbaijan")

    filtered = [r for r in EVIDENCE_LIBRARY
                if (pick == "All" or LEVEL_LABEL[r["level"]] == pick)
                and (not query or query.lower() in
                     (r["title"] + r["key_finding"] + r["meta"] + r["authors"]).lower())]
    st.caption(f"{len(filtered)} of {len(EVIDENCE_LIBRARY)} sources shown")

    for ref in filtered:
        doi_link = (
            f'<p><a href="{esc(ref["url"])}" target="_blank" rel="noopener noreferrer">Open DOI record</a></p>'
            if ref.get("url") else
            "<p><em>Source record needs verification.</em></p>"
        )
        st.markdown(
            f'<div class="card-teal">'
            f'<div style="display:flex;justify-content:space-between;">'
            f'<span class="tag-teal">#{ref["n"]}</span>'
            f'<span style="background:{LEVEL_COLOR[ref["level"]]};color:white;'
            f'padding:2px 10px;border-radius:10px;font-size:.72rem;font-weight:600;">'
            f'{esc(LEVEL_LABEL[ref["level"]])}</span></div>'
            f'<h4 style="margin-top:.6rem;">{esc(ref["title"])}</h4>'
            f'<div style="color:#5C8581;font-size:.88rem;">'
            f'{esc(ref["authors"])} ({ref["year"]})</div>'
            f'<div style="color:#777;font-size:.82rem;margin-top:.3rem;">{esc(ref["meta"])}</div>'
            f'<p style="margin-top:.7rem;"><strong>Key finding:</strong> {esc(ref["key_finding"])}</p>'
            f'{doi_link}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.download_button("📥 Download all sources (CSV)",
                        pd.DataFrame(EVIDENCE_LIBRARY).to_csv(index=False).encode("utf-8-sig"),
                        file_name="neurometric_gaze_evidence.csv", mime="text/csv")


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
            f'<p style="font-family:monospace;font-size:.82rem;color:#5C8581;">'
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
                         y=pivot["stigma_rate"], marker_color="#B85450"))
    fig.add_trace(go.Bar(name="Anti-stigma frame rate", x=pivot["country"],
                         y=pivot["anti_rate"], marker_color="#5C8581"))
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
                     color_continuous_scale=["#B85450", "#D6A56C", "#5C8581"],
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
        'like ATMHPS-AZ exemplify this layer.</p></div>',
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
    info_box("Estimate required sample size from the smallest effect size you consider meaningful "
             "(two-sided α = .05, two independent arms).")
    c1, c2, c3 = st.columns(3)
    d = c1.slider("Expected effect size (Cohen's d)", 0.10, 0.80, 0.30, 0.05, key="framework_d")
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
# 22. SIDEBAR + ROUTER
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div style="padding:.5rem 0 1.2rem 0;"><div class="kicker">THE NEUROMETRIC GAZE</div>'
        '<div style="font-family:Instrument Serif,serif;font-size:1.15rem;margin-top:.3rem;">'
        'Beyond the Unheard</div>'
        f'<div style="color:#5C8581;font-size:.72rem;margin-top:.3rem;">'
        f'Merged Edition · v{APP_VERSION}</div>'
        f'<div style="color:#5C8581;font-size:.72rem;margin-top:.2rem;">Created by {esc(AUTHOR_NAME)}</div></div>',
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
        '<strong>Real data:</strong> None yet<br>'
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
}
import nm_ui
nm_ui.register(ROUTES, SECTIONS)

ROUTES[section]()
