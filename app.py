"""Mortgage approval check: score one applicant or a CSV with the trained LightGBM model.

Run:  uv run streamlit run app.py   (from the project root)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src import predict as P

ROOT = Path(__file__).parent
REASON_LIMIT = 500        # reason codes (SHAP, ~20 ms a row) for at most this many rows of a CSV
CHUNK = 50_000

st.set_page_config(page_title="Mortgage approval check", page_icon=":material/account_balance:",
                   layout="wide")

# ---------- look ----------
# White page, big two-tone type, one solid deep-teal result card as the hero (the product is the visual).
# Client palette: #003135 #024950 #0FA4AF #AFDDE5; rust #964734 only on denials.
st.markdown("""
<style>
:root { --ink:#003135; --ink-2:#3c5a5e; --muted:#62797c; --line:#e1eaeb; --soft:#f3f7f8;
        --teal:#024950; --cyan:#0FA4AF; --ice:#AFDDE5; --rust:#964734; --mono:'JetBrains Mono', monospace; }
.block-container { padding: 24px 40px 80px; max-width: 1320px; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
h2 { font-size: 28px !important; font-weight: 600 !important; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* top bar */
.bar { display: flex; justify-content: space-between; align-items: center; padding: 4px 0 16px;
       border-bottom: 1px solid var(--line); }
.bar .mark { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; color: var(--ink); }
.bar .mark i { width: 22px; height: 22px; border-radius: 6px; background: var(--ink); position: relative; }
.bar .mark i::after { content: ""; position: absolute; left: 13px; top: 5px; width: 2px; height: 12px; background: var(--cyan); }
.bar .meta { font-family: var(--mono); font-size: 12px; color: var(--muted); }
.bar .mark i { flex-shrink: 0; }
@media (max-width: 640px) { .bar .meta { display: none; } }

/* hero: two-tone statement + figures */
.hero { padding: 56px 0 40px; display: grid; grid-template-columns: 1.35fr 1fr; gap: 56px; align-items: end; }
.hero h1 { font-size: clamp(36px, 5.4vw, 68px) !important; line-height: 1.04 !important; font-weight: 600 !important;
           letter-spacing: -0.035em !important; max-width: 17ch; margin: 0 !important; padding: 0 !important; }
.hero h1 .dim { color: #8aa3a6; }
.figs { display: grid; grid-template-columns: 1fr 1fr; gap: 28px 32px; }
.figs div { border-top: 2px solid var(--ink); padding-top: 12px; }
.figs b { display: block; font-family: var(--mono); font-size: 32px; line-height: 40px; font-weight: 500; color: var(--ink); }
.figs span { font-size: 14px; color: var(--ink-2); }
.figs .cut { border-top-color: var(--cyan); }
@media (max-width: 900px) { .hero { grid-template-columns: 1fr; gap: 40px; } }
@media (max-width: 760px) { .hero { padding: 40px 0 24px; } .figs { gap: 24px; }
  .figs b { font-size: 26px; } .block-container { padding: 16px 16px 64px; } }

/* tabs as a segmented control */
div[data-testid="stTabs"] [role="tablist"] { gap: 4px; background: var(--soft); padding: 4px; border-radius: 12px;
       width: fit-content; max-width: 100%; border: 0; }
div[data-testid="stTabs"] [role="tab"] { padding: 8px 16px !important; border-radius: 8px; }
div[data-testid="stTabs"] [role="tab"] p { font-size: 14px; font-weight: 500; color: var(--ink-2); }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: #fff; box-shadow: 0 1px 3px rgba(0,49,53,.12); }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--ink); }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }

/* form */
.st-key-form { border: 1px solid var(--line) !important; border-radius: 20px; padding: 28px !important; }
.step { display: flex; align-items: baseline; gap: 12px; margin: 28px 0 4px; }
.step.first { margin-top: 0; }
.step b { font-size: 17px; font-weight: 600; color: var(--ink); }
.step span { font-size: 13px; color: var(--muted); }
.note { color: var(--muted); font-size: 13px; line-height: 20px; }
div[data-testid="stExpander"] details { border-radius: 20px; border-color: var(--line); margin-top: 16px; }
div[data-testid="stMetricValue"] { font-family: var(--mono); font-weight: 500; }

/* result card: the hero of the tool */
@media (min-width: 900px) { div[data-testid="stColumn"]:has(.result) { position: sticky; top: 56px; align-self: flex-start; } }
.result { background: var(--ink); color: #fff; border-radius: 20px; padding: 28px; container-type: inline-size; }
.result .head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.verdict { font-size: 15px; font-weight: 600; padding: 6px 14px; border-radius: 999px; background: var(--cyan); color: var(--ink); }
.deny .verdict { background: var(--rust); color: #fff; }
.band { font-size: 14px; color: var(--ice); }
.result .num { font-family: var(--mono); font-size: clamp(40px, 26cqi, 72px); white-space: nowrap; line-height: 1; font-weight: 500; letter-spacing: -0.04em; margin: 28px 0 8px; }
.result .sub { font-size: 15px; color: #cfe6ea; }
.ruler { position: relative; height: 28px; margin: 28px 0 6px; }
.ruler .bed { position: absolute; left: 0; right: 0; top: 10px; height: 8px; border-radius: 4px; background: rgba(175,221,229,.18); }
.ruler .fill { position: absolute; left: 0; top: 10px; height: 8px; border-radius: 4px; background: var(--cyan); }
.deny .ruler .fill { background: #c26a54; }
.ruler .cut { position: absolute; top: 0; width: 2px; height: 28px; background: #fff; }
.scale { position: relative; height: 16px; font-family: var(--mono); font-size: 12px; color: var(--ice); }
.scale span { position: absolute; } .scale .r { right: 0; } .scale .c { transform: translateX(-50%); color: #fff; }
.flip { margin-top: 24px; padding-top: 20px; border-top: 1px solid rgba(175,221,229,.2); }
.flip h4 { font-size: 13px !important; font-weight: 500 !important; color: var(--ice) !important; margin: 0 0 10px !important; padding: 0 !important; }
.flip li { font-size: 15px; line-height: 22px; margin: 0 0 6px; color: #fff; }
.flip ul { margin: 0; padding-left: 18px; } .flip p { font-size: 14px; color: #cfe6ea; margin: 0; }
.caveat { font-size: 12px !important; line-height: 18px; color: var(--ice); margin: 20px 0 0 !important; opacity: .85; }

/* drivers */
.why { border: 1px solid var(--line); border-radius: 20px; padding: 24px 28px 16px; margin-top: 16px; }
.why h3 { font-size: 17px !important; font-weight: 600 !important; margin: 0 !important; padding: 0 !important; }
.why .axis, .why .row { display: grid; grid-template-columns: 150px 1fr 1fr 52px; align-items: center; }
.why .axis { font-size: 12px; color: var(--muted); padding: 14px 0 6px; }
.why .axis .l { text-align: right; padding-right: 8px; } .why .axis .rt { padding-left: 8px; }
.why .row { min-height: 44px; border-top: 1px solid var(--line); font-size: 14px; }
.why .name { padding-right: 10px; line-height: 19px; color: var(--ink); }
.why .name em { display: block; font-style: normal; color: var(--muted); font-size: 12px; }
.why .half { height: 14px; display: flex; } .why .half.l { justify-content: flex-end; border-right: 1px solid var(--ink); }
.why .bar { height: 14px; } .why .half.l .bar { border-radius: 4px 0 0 4px; } .why .half:not(.l) .bar { border-radius: 0 4px 4px 0; }
.why .v { font-family: var(--mono); font-size: 13px; color: var(--ink-2); text-align: right; }
@media (max-width: 640px) { .why .axis, .why .row { grid-template-columns: 108px 1fr 1fr 46px; }
  .why { padding: 20px 16px 12px; } .result { padding: 22px; } }

a:focus-visible, button:focus-visible, input:focus-visible, [role="tab"]:focus-visible,
[role="combobox"]:focus-visible, [tabindex]:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--cyan) !important; outline-offset: 2px !important; }
</style>
""", unsafe_allow_html=True)

AGE = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]
LOAN_TYPE = {"1": "Conventional", "2": "FHA", "3": "VA", "4": "USDA"}
PURPOSE = {"1": "Home purchase", "31": "Refinance", "32": "Cash-out refinance", "2": "Home improvement", "4": "Other"}
LIEN = {"1": "First lien", "2": "Second lien"}
OCC = {"1": "Main home", "2": "Second home", "3": "Investment"}
BUILD = {"1": "Site-built", "2": "Manufactured"}
DTI_CHOICES = ["<20%", "20%-<30%", "30%-<36%"] + [str(i) for i in range(36, 50)] + ["50%-60%", ">60%"]


def dti_text(d: str) -> str:
    return d if "%" in d else f"{d}%"


def band(p: float) -> str:
    """Confidence in words, so the number is not the only cue (PAIR: calibrate trust)."""
    gap = abs(p - P.threshold())
    return "Clear call" if gap >= 0.25 else "Leaning" if gap >= 0.10 else "Close to the cutoff"


def flips(row: pd.DataFrame, denied: bool, auto_ltv: bool) -> list[str]:
    """Smallest single change to debt-to-income, loan amount or co-applicant that flips the decision
    (a counterfactual, after Wachter et al. 2017). One batch of model calls, no SHAP."""
    r = row.iloc[0]
    cands, labels = [], []
    def add(change: dict, label: str):
        c = r.copy()
        for k, v in change.items():
            c[k] = v
        if auto_ltv and "loan_amount" in change:
            c["combined_loan_to_value_ratio"] = round(c["loan_amount"] / c["property_value"] * 100, 1)
        cands.append(c); labels.append(label)
    i = DTI_CHOICES.index(r["debt_to_income_ratio"])
    dti_path = DTI_CHOICES[:i][::-1] if denied else DTI_CHOICES[i + 1:]
    for d in dti_path:
        add({"debt_to_income_ratio": d}, f"debt-to-income at {dti_text(d)}")
    steps = [-s for s in range(5, 55, 5)] if denied else list(range(5, 105, 5))
    for s in steps:
        amt = round(r["loan_amount"] * (1 + s / 100) / 1000) * 1000
        add({"loan_amount": amt}, f"a loan of ${amt:,.0f} ({s:+d}%)")
    if denied and not r["has_coapplicant"]:
        add({"has_coapplicant": 1}, "a co-applicant on the loan")
    res = P.score(pd.DataFrame(cands).reset_index(drop=True), reasons=False)
    flipped = (res["decision"] == "Approved") if denied else (res["decision"] == "Denied")
    out, seen = [], set()
    for lab, ok in zip(labels, flipped):
        kind = lab.split(" ")[0] + lab.split(" ")[1]
        if ok and kind not in seen:    # first (smallest) flip of each kind
            seen.add(kind); out.append(lab)
    return out


def result_html(p_deny: float, changes: list[str]) -> str:
    cut = P.threshold()
    denied = p_deny >= cut
    gap = abs(p_deny - cut) * 100
    if changes:
        items = "".join(f"<li>{c}</li>" for c in changes)
        flip = (f"<h4>{'Would be approved with' if denied else 'Would be denied with'}</h4><ul>{items}</ul>")
    else:
        flip = ("<h4>What would change it</h4><p>No single change to debt-to-income, loan amount"
                f"{' or a co-applicant' if denied else ''} flips this decision.</p>")
    return f"""
<div class="result {'deny' if denied else 'approve'}">
  <div class="head"><span class="verdict">{'Denied' if denied else 'Approved'}</span><span class="band">{band(p_deny)}</span></div>
  <div class="num">{p_deny:.1%}</div>
  <div class="sub">chance of denial, {gap:.1f} points {'above' if denied else 'below'} the {cut:.1%} cutoff</div>
  <div class="ruler" role="img" aria-label="Denial probability {p_deny:.0%} against a cutoff of {cut:.0%}">
    <div class="bed"></div><div class="fill" style="width:{max(p_deny*100, 1):.1f}%"></div>
    <div class="cut" style="left:{cut*100:.1f}%"></div></div>
  <div class="scale"><span>0%</span><span class="c" style="left:{cut*100:.1f}%">cutoff</span><span class="r">100%</span></div>
  <div class="flip">{flip}</div>
  <p class="caveat">The model copies past lender decisions and has no credit score. Treat it as a second opinion.</p>
</div>"""


def why_html(contrib: pd.Series, shown: dict, n: int = 4) -> str:
    """Top inputs that moved this decision: denial left of the line, approval right of it."""
    scale = max(contrib.abs().max(), 1e-9)
    picked = pd.concat([contrib[contrib < 0].sort_values().head(n),
                        contrib[contrib > 0].sort_values(ascending=False).head(n)]).sort_values()
    def bar(v):
        b = f'<div class="bar" style="width:{abs(v) / scale * 100:.0f}%;background:{"#964734" if v < 0 else "#0FA4AF"}"></div>'
        return f'<div class="half l">{b if v < 0 else ""}</div><div class="half">{b if v > 0 else ""}</div>'
    rows = "".join(f'<div class="row"><span class="name">{P.LABELS.get(k, k)}<em>{shown.get(k, "")}</em></span>'
                   f'{bar(v)}<span class="v">{v:+.2f}</span></div>' for k, v in picked.items())
    return (f'<div class="why"><h3>Why</h3><div class="axis"><span></span><span class="l">← denial</span>'
            f'<span class="rt">approval →</span><span></span></div>{rows}</div>')


# ---------- top bar + hero ----------
m = pd.read_csv(ROOT / "reports/tables/test_metrics.csv", index_col=0).loc["LightGBM"]
stats = [(f"{m['ROC-AUC']:.3f}", "ROC-AUC on 924,279 unseen applications", ""),
         (f"{m['precision (denied)']:.0%}", "of model denials the lender also denied", ""),
         (f"{m['recall (denied)']:.0%}", "of real denials the model caught", ""),
         (f"{P.threshold():.1%}", "denial cutoff", "cut")]
st.markdown(f"""
<div class="bar"><div class="mark"><i></i>Mortgage approval check</div>
  <div class="meta">HMDA 2025 · LightGBM · 6,161,860 applications</div></div>
<div class="hero">
  <h1>Score a mortgage application. <span class="dim">See why the model decided, and what would change it.</span></h1>
  <div class="figs">{"".join(f'<div class="{c}"><b>{n}</b><span>{t}</span></div>' for n, t, c in stats)}</div>
</div>""", unsafe_allow_html=True)

tab_one, tab_csv, tab_about, tab_cmp = st.tabs(["One applicant", "CSV upload", "How the model decides", "Model comparison"])

# ---------- one applicant ----------
with tab_one:
    st.write("")
    left, right = st.columns([1.15, 1], gap="large")
    with left, st.container(key="form"):
        st.markdown('<div class="step first"><b>Loan</b><span>what they are borrowing</span></div>', unsafe_allow_html=True)
        loan_amount = st.number_input("Loan amount ($)", 5_000, 5_000_000, 285_000, step=5_000)
        a, b = st.columns(2)
        purpose = a.selectbox("Loan purpose", list(PURPOSE), format_func=PURPOSE.get)
        loan_type = b.selectbox("Loan type", list(LOAN_TYPE), format_func=LOAN_TYPE.get)
        lien = a.selectbox("Lien position", list(LIEN), format_func=LIEN.get)
        term_years = b.selectbox("Loan term", [10, 15, 20, 25, 30, 40], index=4,
                                 format_func=lambda y: f"{y} years")

        st.markdown('<div class="step"><b>Applicant</b><span>who is borrowing</span></div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        income_k = a.number_input("Yearly income ($)", 1_000, 10_000_000, 110_000, step=5_000,
                                  disabled=st.session_state.get("no_income", False)) / 1000
        dti = b.selectbox("Debt-to-income", DTI_CHOICES, index=DTI_CHOICES.index("38"),
                          help="Monthly debt payments as a share of monthly income, as HMDA reports it.")
        age = a.selectbox("Applicant age", AGE, index=2)
        with b:
            st.write("")
            coapp = st.toggle("Co-applicant on the loan", value=False)
            no_income = st.toggle("Income not reported", key="no_income",
                                  help="Streamline refinances often skip income checks.")
        if dti in ("50%-60%", ">60%"):
            st.markdown('<div class="note">Above 49% the denial risk jumps sharply. This is not a bug: '
                        "in the real data denials rise from 11.5% at 49% to 31.5% at 50-60%, because 50% "
                        "is a common lender limit, and HMDA reports anything above 49% only as a range."
                        "</div>", unsafe_allow_html=True)

        st.markdown('<div class="step"><b>Property</b><span>what secures the loan</span></div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        property_value = a.number_input("Property value ($)", 10_000, 20_000_000, 360_000, step=5_000)
        state = b.selectbox("State", P.categories()["state_code"], index=P.categories()["state_code"].index("TX"))
        occupancy = a.selectbox("Occupancy", list(OCC), format_func=OCC.get)
        construction = b.selectbox("Construction", list(BUILD), format_func=BUILD.get)
        auto_ltv = st.toggle("Calculate loan-to-value from the loan and property", value=True)
        if auto_ltv:
            ltv = round(loan_amount / property_value * 100, 1)
            st.markdown(f'<div class="note">Combined loan-to-value: <b>{ltv:.1f}%</b></div>',
                        unsafe_allow_html=True)
        else:
            ltv = st.number_input("Combined loan-to-value (%)", 1.0, 250.0, 80.0, step=0.5,
                                  help="All loans on the property divided by its value.")

    row = pd.DataFrame([dict(
        loan_amount=loan_amount, income=np.nan if no_income else income_k, property_value=property_value,
        combined_loan_to_value_ratio=ltv, debt_to_income_ratio=dti, loan_term=term_years * 12,
        loan_type=loan_type, loan_purpose=purpose, lien_status=lien, occupancy_type=occupancy,
        construction_method=construction, applicant_age=age, state_code=state,
        has_coapplicant=int(coapp), income_missing=int(no_income))])
    res = P.score(row)
    p_deny = float(res["denial_probability"].iloc[0])
    contrib = res.attrs["contributions"].iloc[0]

    shown = {   # the value each reason refers to, as the applicant entered it
        "loan_amount": f"${loan_amount:,.0f}", "income": "not reported" if no_income else f"${income_k*1000:,.0f}",
        "property_value": f"${property_value:,.0f}", "combined_loan_to_value_ratio": f"{ltv:.1f}%",
        "debt_to_income_ratio": dti_text(dti), "loan_term": f"{term_years} years",
        "loan_type": LOAN_TYPE[loan_type], "loan_purpose": PURPOSE[purpose], "lien_status": LIEN[lien],
        "occupancy_type": OCC[occupancy], "construction_method": BUILD[construction],
        "applicant_age": age, "state_code": state, "has_coapplicant": "yes" if coapp else "no",
        "income_missing": "yes" if no_income else "no",
        "loan_to_income": "n/a" if no_income else f"{loan_amount / (income_k * 1000):.1f}x income",
        "property_to_income": "n/a" if no_income else f"{property_value / (income_k * 1000):.1f}x income",
    }

    with right:
        changes = flips(row, p_deny >= P.threshold(), auto_ltv)
        st.markdown(result_html(p_deny, changes), unsafe_allow_html=True)
        st.markdown(why_html(contrib, shown), unsafe_allow_html=True)
        with st.expander("All inputs and their effect"):
            full = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
            st.dataframe(pd.DataFrame({"Input": [P.LABELS.get(k, k) for k in full.index],
                                       "Value": [shown.get(k, "") for k in full.index],
                                       "Effect": full.values}),
                         hide_index=True, width="stretch",
                         column_config={"Effect": st.column_config.NumberColumn(format="%+.2f")})
            st.caption("Effect is the SHAP value: negative pushes toward denial, positive toward approval. "
                       "Race, sex and ethnicity are never inputs.")

# ---------- CSV upload ----------
with tab_csv:
    st.write("")
    st.header("Score a CSV of applications", anchor=False)
    st.markdown(
        "One row per application, with these columns: " +
        ", ".join(f"`{c}`" for c in P.INPUT_COLUMNS) +
        ". Optional: `income_missing`, an ID column, and `approved` (1 or 0) if you know the real "
        "outcome, which adds an accuracy check. Codes follow HMDA, as in the template.")
    t1, t2, _ = st.columns([1, 1.2, 2])
    t1.download_button("Template CSV", (ROOT / "data/sample/template.csv").read_bytes(),
                       "template.csv", "text/csv", icon=":material/download:", width="stretch")
    t2.download_button("500 test applications",
                       (ROOT / "data/sample/sample_applications.csv").read_bytes(),
                       "sample_applications.csv", "text/csv", icon=":material/download:", width="stretch")

    up = st.file_uploader("Upload a CSV", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:  # unreadable file: say so, keep the page working
            st.error(f"That file could not be read as CSV: {e}")
            st.stop()
        problems = P.validate(df)
        if problems:
            st.error("The file can't be scored yet:\n\n" + "\n".join(f"- {p}" for p in problems))
            st.stop()

        bar = st.progress(0.0, text=f"Scoring {len(df):,} applications")
        parts = []
        for i in range(0, len(df), CHUNK):   # decisions for every row: fast
            parts.append(P.score(df.iloc[i:i + CHUNK], reasons=False))
            bar.progress(min(1.0, (i + CHUNK) / len(df)), text=f"Scoring {len(df):,} applications")
        out = pd.concat(parts)
        bar.progress(1.0, text=f"Working out reasons for {min(len(df), REASON_LIMIT):,} rows")
        need = out.index[:REASON_LIMIT]       # reasons (SHAP) cost ~20 ms a row, so they are capped
        out["top_reasons"] = ""
        out.loc[need, "top_reasons"] = P.score(df.loc[need])["top_reasons"]
        bar.empty()

        n_den = int((out["decision"] == "Denied").sum())
        m = st.columns(4)
        m[0].metric("Applications", f"{len(out):,}")
        m[1].metric(f"Approved · {(len(out) - n_den) / len(out):.1%}", f"{len(out) - n_den:,}")
        m[2].metric(f"Denied · {n_den / len(out):.1%}", f"{n_den:,}")
        m[3].metric("Mean denial probability", f"{out['denial_probability'].mean():.1%}")

        if "approved" in df.columns and df["approved"].isin([0, 1]).all():
            real_deny = 1 - df["approved"].astype(int)
            pred_deny = (out["decision"] == "Denied").astype(int)
            st.markdown("**Against the real outcomes in your file**")
            k = st.columns(4)
            k[0].metric("Matches the lender", f"{(real_deny == pred_deny).mean():.1%}")
            if real_deny.nunique() == 2:
                k[1].metric("ROC-AUC", f"{roc_auc_score(df['approved'], 1 - out['denial_probability']):.3f}")
            k[2].metric("Denials that were real", f"{precision_score(real_deny, pred_deny, zero_division=0):.1%}")
            k[3].metric("Real denials caught", f"{recall_score(real_deny, pred_deny, zero_division=0):.1%}")

        table = out.copy()
        if len(df) > REASON_LIMIT:
            st.caption(f"Reasons are listed for the first {REASON_LIMIT:,} rows; every row has a decision.")
        first = [c for c in table.columns if c not in ("decision", "denial_probability", "top_reasons")]
        table = table[first[:1] + ["decision", "denial_probability", "top_reasons"] + first[1:]]
        if len(table) <= 20_000:   # colouring every cell is slow on very large files
            floats = [c for c in table.select_dtypes("float").columns if c != "denial_probability"]
            table = table.style.format(precision=1, subset=floats).map(
                lambda v: "color:#964734;font-weight:600" if v == "Denied" else "color:#024950;font-weight:600",
                subset=["decision"])
        st.dataframe(
            table, width="stretch", height=min(460, 38 + 35 * len(out)), hide_index=True,
            column_config={
                "denial_probability": st.column_config.ProgressColumn(
                    "Denial probability", format="percent", min_value=0.0, max_value=1.0),
                "decision": st.column_config.TextColumn("Decision"),
                "top_reasons": st.column_config.TextColumn("Top reasons toward denial", width="large"),
            })
        st.download_button("Download results", out.to_csv(index=False).encode(),
                           "scored_applications.csv", "text/csv", type="primary", icon=":material/download:")

# ---------- how it decides ----------
with tab_about:
    st.write("")
    st.header("What the model looks at", anchor=False)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("""
**Inputs (17 features).** Loan amount, purpose, type, lien position and term; yearly income and
debt-to-income; property value, combined loan-to-value, occupancy and construction; applicant age,
state, a co-applicant, whether income was reported; and two ratios built from these: loan to income
and property to income.

**Never used.** Race, sex and ethnicity, which are kept aside for the fairness check below. Interest
rate, fees and denial reasons, which only exist after a decision. Whether DTI or loan-to-value was
left blank, because lenders leave those blank after denying early, so the blank itself gives the
answer away.

**The decision.** LightGBM with 4,350 trees gives a denial probability. At
{:.1%} or above the application is denied; the cutoff was picked on 924,279 validation applications
for the best balance between catching denials and not denying good applicants.
""".format(P.threshold()))
        st.markdown("**Strongest drivers** (mean absolute SHAP on 5,000 validation applications)")
        imp = pd.read_csv(ROOT / "reports/tables/shap_importance.csv", index_col=0).iloc[:, 0]
        imp.index = [P.LABELS.get(i, i) for i in imp.index]
        st.bar_chart(imp.head(10).sort_values(), horizontal=True, color="#024950", height=330)
    with b:
        st.markdown("**Fairness on the test set** (approval rate and good applicants wrongly denied)")
        rows = []
        for f, ref in [("derived_race", "White"), ("derived_sex", "Male"), ("applicant_age", "35-44")]:
            t = pd.read_csv(ROOT / f"reports/tables/fairness_{f}.csv", index_col=0)
            for g in t.index[:5]:
                rows.append({"Group": g, "Model approval": t.loc[g, "predicted approval %"] / 100,
                             "Disparate impact": t.loc[g, "disparate impact"],
                             "Good applicants denied": t.loc[g, "false denial %"] / 100})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420, column_config={
            "Model approval": st.column_config.NumberColumn(format="percent"),
            "Good applicants denied": st.column_config.NumberColumn(format="percent"),
            "Disparate impact": st.column_config.NumberColumn(format="%.3f")})
        st.markdown("""
Every group stays above the 0.8 disparate-impact line. Error rates still differ: good applicants who
are Black (10.0%), American Indian (9.3%), female (8.8%) or over 74 (14.0%) are wrongly denied more
often than White (6.1%), male (7.0%) or 35-44 (4.9%) applicants.

**Limits.** Public HMDA data has no credit score, and the model copies what lenders decided, not
whether borrowers repaid. Use it to study decisions, not to make them.
""")

# ---------- model comparison ----------
with tab_cmp:
    st.write("")
    st.header("Three models, same test set", anchor=False)
    st.caption("924,279 applications none of the models saw in training. The app uses LightGBM; "
               "the other two are there for comparison.")
    res = pd.read_csv(ROOT / "reports/tables/test_metrics.csv", index_col=0)
    cmp = res[["ROC-AUC", "PR-AUC (denied)", "F1 (denied)"]].rename(index={"LightGBM": "LightGBM (used)"})
    cmp.loc["Random guess"] = [0.5, 0.182, 0.182 * 2 / 1.182]   # 18.2% denial rate
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.dataframe(cmp, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in cmp.columns})
        st.bar_chart(cmp.drop("Random guess").T, stack=False, height=300,
                     color=["#AFDDE5", "#0FA4AF", "#024950"])
    with b:
        st.markdown("""
**What each number means.**
ROC-AUC: how often a denied applicant is ranked riskier than an approved one.
PR-AUC: how well the model finds denials, the rare 18% of applications.
F1: the balance between catching denials and not denying good applicants.

**Why ~0.7 is still a good result.**
A random guess scores 0.18 PR-AUC; LightGBM scores 0.73, four times better. The numbers are
capped by the data, not the model: public HMDA has no credit score, credit history, assets or
employment, which are the main reasons lenders deny loans. Many denials also come from
paperwork or appraisal problems the data never shows. Given only what is public, the model
separates approvals from denials well, and the gap over the baseline is what counts.
""")
