"""
nm_ui.py — Streamlit modules for The Neurometric Gaze v4.0
Replaces / adds sections. Depends only on streamlit, pandas, numpy, plotly and nm_core / nm_benchmark.
Call register(ROUTES, SECTIONS) from the main app (see README_v4.md).
"""
from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import nm_benchmark as B
import nm_core as C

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
    _hdr("MEASURED ACCURACY · NOT ASSUMED", "NLP Benchmark & Accuracy",
         "Every accuracy figure is computed here from labelled data, with 95% CIs. Nothing is asserted.")
    _box("danger", "<strong>Read this first.</strong> The DEV set was written together with the rules (≈100% by construction). "
                   "The TEST set was frozen before first evaluation but is still authored by the same party — it is <em>not</em> independent "
                   "human annotation. A claim of “≥ 90 % accuracy” is only defensible on an independent, human-labelled, "
                   "representative sample, with inter-annotator κ reported and the <strong>lower</strong> 95% bound near the target.")
    task = st.selectbox("Task", ["Stigma stance (5-class, sentence)", "Crisis screen (binary)", "PII screen (binary)", "Themes (multi-label)"])
    split = st.radio("Split", ["TEST (blind, first-run)", "DEV (tuned — optimistic)"], horizontal=True)
    key = {"Stigma stance (5-class, sentence)": "STANCE", "Crisis screen (binary)": "CRISIS",
           "PII screen (binary)": "PII", "Themes (multi-label)": "THEMES"}[task]
    data = getattr(B, f"{key}_{'TEST' if split.startswith('TEST') else 'DEV'}")
    r = _task_eval(task, data)

    if r["kind"] == "theme":
        m = st.columns(3)
        m[0].metric("Micro precision", _f(r["p"]))
        m[1].metric("Micro recall", _f(r["r"]))
        m[2].metric("Micro F1", _f(r["f1"]), "≥ target" if r["f1"] >= TARGET else "below 0.90 target", delta_color="off")
        if r["errs"]:
            st.dataframe(pd.DataFrame(r["errs"], columns=["text", "gold", "predicted"]), hide_index=True, **STRETCH)
        return

    rep = r["rep"]
    acc, (lo, hi) = rep["accuracy"], rep["acc_ci"]
    m = st.columns(4)
    m[0].metric("Accuracy", f"{acc * 100:.1f}%", f"95% CI {lo * 100:.0f}–{hi * 100:.0f}%", delta_color="off")
    m[1].metric("n items", rep["n"])
    if r["kind"] == "multi":
        m[2].metric("Macro-F1", _f(rep["macro_f1"]), f"CI {_f(rep['macro_f1_ci'][0], 2)}–{_f(rep['macro_f1_ci'][1], 2)}", delta_color="off")
        m[3].metric("Cohen's κ (vs gold)", _f(rep["kappa"]))
    else:
        m[2].metric("Sensitivity", f"{rep['sensitivity'] * 100:.1f}%", f"CI {rep['sens_ci'][0] * 100:.0f}–{rep['sens_ci'][1] * 100:.0f}%", delta_color="off")
        m[3].metric("Specificity", f"{rep['specificity'] * 100:.1f}%", f"CI {rep['spec_ci'][0] * 100:.0f}–{rep['spec_ci'][1] * 100:.0f}%", delta_color="off")
    status = ("✅ lower 95% bound ≥ 90%" if lo >= TARGET else "◑ point estimate ≥ 90% but lower bound < 90% — sample too small/uncertain"
              if acc >= TARGET else "❌ below the 90% target")
    _box("info" if acc >= TARGET else "danger", f"<strong>Target check:</strong> {status}")
    if task.startswith("Crisis"):
        st.caption("For a safety screen, sensitivity (missed cases) matters more than accuracy. A rule list cannot cover implicit ideation; "
                   "the app must never present 'no flag' as 'no risk'.")
    if r["kind"] == "multi":
        st.markdown("**Confusion matrix** (rows = gold, columns = predicted)")
        st.dataframe(rep["confusion"], **STRETCH)
        st.dataframe(rep["per_class"].round(3), hide_index=True, **STRETCH)
    errs = [{"text": r["texts"][i], "gold": r["yt"][i], "predicted": r["yp"][i]} for i in rep["errors"]]
    st.markdown(f"**Errors ({len(errs)})** — read these; they show which rules need work.")
    if errs:
        st.dataframe(pd.DataFrame(errs), hide_index=True, **STRETCH)

    st.divider()
    st.markdown("### Evaluate on YOUR labelled data")
    st.caption("CSV with columns `text` and `label`. Labels: stance → none / endorsing / critical_or_reported / self_referential / unclear; "
               "crisis / pii → 0 or 1. Use ≥ 2 independent annotators and compute κ between them first.")
    task2 = st.selectbox("Task for your file", ["stance", "crisis", "pii"], key="bm_task2")
    up = st.file_uploader("Labelled CSV", type=["csv"], key="bm_up")
    if up is not None:
        d = pd.read_csv(up)
        if {"text", "label"} <= set(d.columns):
            d = d.dropna(subset=["text", "label"])
            if task2 == "stance":
                yp = [C.sentence_stance(t) for t in d["text"]]
                rep2 = C.classification_report(d["label"].astype(str), yp)
                st.metric("Accuracy", f"{rep2['accuracy'] * 100:.1f}%", f"95% CI {rep2['acc_ci'][0] * 100:.0f}–{rep2['acc_ci'][1] * 100:.0f}%", delta_color="off")
                st.write(f"Macro-F1 {_f(rep2['macro_f1'])} · κ {_f(rep2['kappa'])} · n = {rep2['n']}")
                st.dataframe(rep2["confusion"], **STRETCH)
            else:
                fn = C.detect_crisis if task2 == "crisis" else (lambda t: bool(C.detect_pii(t)))
                rb = C.binary_report(d["label"].astype(int), [int(fn(t)) for t in d["text"]])
                st.metric("Accuracy", f"{rb['accuracy'] * 100:.1f}%", f"95% CI {rb['acc_ci'][0] * 100:.0f}–{rb['acc_ci'][1] * 100:.0f}%", delta_color="off")
                st.write(f"Sensitivity {_f(rb['sensitivity'])} · Specificity {_f(rb['specificity'])} · n = {rb['n']}")
        else:
            st.error("The file needs `text` and `label` columns.")


# =============================================================================
# 3. SURVEY EVIDENCE HUB
# =============================================================================

EVIDENCE_V4: List[Dict[str, Any]] = [
    {"id": "E1", "ref": "Crockett MA, Núñez D, Martínez P, et al. (2025). Interventions to reduce mental health stigma in young people: "
                        "a systematic review and meta-analysis. JAMA Netw Open 8(1):e2454730.",
     "doi": "10.1001/jamanetworkopen.2024.54730", "design": "Systematic review + 3-level meta-analysis; 97 RCTs, 43,852 young people (10–24 y)",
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


def render_evidence_v4() -> None:
    _hdr("INTERNATIONAL SURVEY & TRIAL EVIDENCE", "Evidence Hub v4",
         "Each entry carries a verification status. Effect sizes are only shown when they were checked against the source.")
    _box("info", "Statuses: <strong>VERIFIED</strong> = bibliographic record and quoted numbers checked against the source on the date shown. "
                 "<strong>UNVERIFIED</strong> = recalled from the literature; run the Crossref check (needs internet) and read the paper before citing.")
    q = st.text_input("Filter", placeholder="stigma, invariance, media…")
    for e in EVIDENCE_V4:
        blob = (e["ref"] + e["findings"] + e["design"]).lower()
        if q and q.lower() not in blob:
            continue
        color = "#5C8581" if e["status"].startswith("VERIFIED") else "#D6A56C"
        st.markdown(
            f'<div class="card-teal"><span class="tag-teal">{e["id"]}</span>'
            f'<span style="background:{color};color:white;padding:2px 10px;border-radius:10px;font-size:.72rem;font-weight:600;">{e["status"]}</span>'
            f'<p style="margin-top:.6rem;"><strong>{e["ref"]}</strong></p>'
            f'<div style="color:#777;font-size:.82rem;">{e["design"]}</div>'
            f'<p style="margin-top:.5rem;">{e["findings"]}</p>'
            f'<a href="https://doi.org/{e["doi"]}" target="_blank" rel="noopener noreferrer">doi:{e["doi"]}</a></div>',
            unsafe_allow_html=True)
        if st.button("Verify DOI via Crossref", key=f"cr_{e['id']}"):
            res = crossref_check(e["doi"], e["ref"])
            if res["ok"]:
                st.success(f"Crossref: “{res['title']}” · {res['journal']} · {res['year']} · title similarity {res['similarity']}")
            else:
                st.warning(f"Could not reach Crossref ({res['error']}). Check the DOI manually.")
    st.divider()
    st.markdown("### Pooled-effect reference (E1, verified) — for power planning")
    ref = pd.DataFrame([("Knowledge", 0.66, 0.43, 0.89), ("Attitudes", 0.38, 0.20, 0.56), ("Behaviours", 0.29, 0.13, 0.45),
                        ("General stigma", 0.20, 0.06, 0.34), ("Help-seeking attitudes", 0.18, 0.09, 0.28),
                        ("Help-seeking intentions", 0.14, 0.07, 0.21)], columns=["Outcome", "SMD", "lo", "hi"])
    fig = go.Figure(go.Scatter(x=ref["SMD"], y=ref["Outcome"], mode="markers",
                               error_x=dict(type="data", symmetric=False, array=ref["hi"] - ref["SMD"], arrayminus=ref["SMD"] - ref["lo"])))
    fig.update_layout(height=320, xaxis_title="Hedges g (95% CI)", margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, **STRETCH)
    st.caption("Plan around the LOWER bounds, not the point estimates: pooled published effects are optimistic (publication bias, short follow-up).")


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
def register(routes: Dict[str, Any], sections: List[str]) -> None:
    """Replace sections 08/09 and append two new sections; returns nothing, mutates both arguments."""
    for i, s in enumerate(sections):
        if s.startswith("08"):
            routes[s] = render_evidence_v4
        if s.startswith("09"):
            routes[s] = render_research_lab_v4
    for name, fn in (("14 · NLP Benchmark", render_benchmark), ("15 · Survey Design", render_survey_design)):
        if name not in sections:
            sections.append(name)
        routes[name] = fn
