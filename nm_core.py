"""
nm_core.py — The Neurometric Gaze · scientific engine (v4.0)
=============================================================
Streamlit-free, unit-testable. Contains:

  A. Text engine (EN + AZ): folding, negation, sentence-level stance, crisis levels, PII
  B. Psychometrics: alpha (Feldt + bootstrap CI), omega_total (one-factor PAF + CI),
     Horn parallel analysis, item analysis, invariance *screening* (Tucker phi)
  C. Inference: Hedges g (+ analytic and bootstrap CI), Welch / Mann-Whitney, paired dz,
     ANCOVA with HC3 robust SE, ICC(1) + design effect, Holm / BH correction
  D. Power: exact noncentral-t power, paired and two-sample, cluster-inflated N
  E. Survey methods: raking (IPF), Kish effective N, weighted proportion CI, sample size for proportions
  F. Evaluation: confusion matrix, P/R/F1, Cohen's kappa, Wilson CI, bootstrap CI

Honest scope: the text engine is a transparent rule system. Its accuracy is a measured quantity
(see nm_benchmark.py), never an assumed one.
"""
from __future__ import annotations

import hashlib
import math
import re
from bisect import bisect_left
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats as sps
    HAS_SCIPY = True
except Exception:  # pragma: no cover
    sps = None
    HAS_SCIPY = False

ENGINE_VERSION = "4.0"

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
    "want to disappear", "wish i wasn't here", "can't go on", "cannot go on", "no point in living",
    "no point in going on", "give up on life", "nobody would miss me", "better without me",
    "intihar*", "ozumu oldur*", "olmek isteyirem", "olmek isteyirdim", "yasamaq istemirem",
    "yasamaq istemirdim", "heyatima son", "ozume zerer", "ozumu kes*"]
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
NAME_INTRO_RE = re.compile(r"(?i:my name is|i am called|call me|adım|adim|mənim adım|menim adim)\s+[A-ZƏÖÜŞÇĞİ][a-zəöüşçğıi]+")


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


def assess_crisis(text: str) -> Dict[str, Any]:
    """High-recall screen. level: first_person | possible | informational. Never a risk score."""
    raw = str(text or "")
    f = fold(raw)
    matches = []
    for a, b, s in _sentence_spans(raw):
        fs = fold(s)
        if CRISIS_FALSE_RX.search(fs):
            fs = CRISIS_FALSE_RX.sub(" ", fs)
        for m in CRISIS_RX.finditer(fs):
            toks = set(TOKEN_RE.findall(fs))
            fp = bool(toks & FIRST_PERSON) or any(k in m.group(0) for k in CRISIS_INHERENT_FP)
            level = "first_person" if fp else ("informational" if CRISIS_INFO_RX.search(fs) else "possible")
            matches.append({"phrase": m.group(0), "level": level, "context": s[:200]})
    order = {"first_person": 3, "possible": 2, "informational": 1}
    level = max((m["level"] for m in matches), key=lambda x: order[x]) if matches else "none"
    return {"flagged": bool(matches), "level": level, "matches": matches}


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


def analyze_story_text(text: str) -> Dict[str, Any]:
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
