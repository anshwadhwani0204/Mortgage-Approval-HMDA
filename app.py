"""Mortgage approval check: score one applicant or a CSV with the trained LightGBM model.

Run:  uv run streamlit run app.py   (from the project root)
"""
from pathlib import Path

import math

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score)

from src import predict as P

ROOT = Path(__file__).parent
REASON_LIMIT = 500        # reason codes (SHAP, ~20 ms a row) for at most this many rows of a CSV
CHUNK = 50_000

st.set_page_config(page_title="Mortgage approval check", page_icon=":material/account_balance:",
                   layout="wide")

# ---------- look: the client's palette (theme in .streamlit/config.toml + these rules) ----------
st.markdown("""
<style>
:root { --deep:#003135; --teal:#024950; --cyan:#0FA4AF; --ice:#AFDDE5; --rust:#964734;
        --ink:#003135; --muted:#4b6b70; --line:#cfe4e8; --surface:#ffffff; --tint:#e3f1f4; }
.block-container { padding-top: 1.6rem; max-width: 1200px; }
h2 { font-weight: 600 !important; letter-spacing: -0.02em; font-size: 1.45rem !important; color: var(--deep); }

/* header band */
.band { background: radial-gradient(120% 140% at 100% 0%, #0FA4AF33 0%, transparent 55%),
                    linear-gradient(135deg, var(--deep) 0%, var(--teal) 100%);
        border-radius: 1.1rem; padding: 2.4rem 2.6rem 2.2rem; color: #fff; position: relative; overflow: hidden; }
.band::after { content:""; position:absolute; right:-80px; bottom:-120px; width:340px; height:340px;
        border-radius:50%; border: 40px solid #AFDDE51a; }
.band .eyebrow { display:inline-flex; gap:.5rem; align-items:center; font-family:'Geist Mono', monospace;
        font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; color: var(--ice);
        background:#AFDDE51a; border:1px solid #AFDDE533; padding:.3rem .7rem; border-radius:99px; }
.band .eyebrow i { width:7px; height:7px; border-radius:50%; background: var(--cyan); display:inline-block; }
.band h1 { color:#fff !important; font-weight:600 !important; letter-spacing:-0.035em; line-height:1.04 !important;
        font-size: clamp(2.1rem, 4.4vw, 3.5rem) !important; margin: 1rem 0 .7rem !important; padding:0 !important; max-width: 16ch; }
.band .lead { color: #d6eef2; font-size: 1.08rem; line-height: 1.55; max-width: 44rem; margin:0; }
.stats { display:grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin-top: 1.8rem; position:relative; z-index:1; }
.stat { background:#ffffff12; border:1px solid #AFDDE533; border-radius:.8rem; padding: 1rem 1.1rem; }
.stat b { display:block; font-size: 1.75rem; font-weight: 600; letter-spacing:-0.02em; color:#fff; }
.stat span { color: var(--ice); font-size: .86rem; }
@media (max-width: 640px) { .band { padding: 1.6rem 1.3rem; } .stats { grid-template-columns: 1fr 1fr; gap:.5rem; }
  .stat { padding:.75rem .8rem; } .stat b { font-size: 1.35rem; } }

/* tabs */
div[data-testid="stTabs"] [role="tablist"] { gap: .4rem; border-bottom: 1px solid var(--line); }
div[data-testid="stTabs"] [role="tab"] { padding: .6rem 1.1rem !important; border-radius: .6rem .6rem 0 0; }
div[data-testid="stTabs"] [role="tab"] p { font-size: 1rem; font-weight: 600; color: var(--muted); }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--surface); }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--teal); }
div[data-baseweb="tab-highlight"] { background-color: var(--cyan) !important; height: 3px !important; }

/* form cards */
.card-tag { display:flex; align-items:center; gap:.55rem; font-weight:600; font-size:.95rem; color: var(--deep); margin:0 0 .3rem; }
.card-tag i { width:28px; height:28px; border-radius:8px; background: var(--tint); color: var(--teal);
        display:inline-flex; align-items:center; justify-content:center; font-style:normal; font-size:.8rem; font-family:'Geist Mono', monospace; }
div[data-testid="stVerticalBlock"]:has(.card-tag):not(:has(div[data-testid="stVerticalBlock"] .card-tag)) {
  background: var(--surface); box-shadow: 0 1px 2px #00313510, 0 6px 20px -12px #0031352e; }

/* decision card */
@media (min-width: 900px) {
  div[data-testid="stColumn"]:has(.verdict) { position: sticky; top: 3.5rem; align-self: flex-start; } }
.verdict { background: var(--surface); border-radius: 1rem; overflow: hidden;
        box-shadow: 0 1px 2px #00313512, 0 14px 34px -18px #00313555; border:1px solid var(--line); }
.verdict .head { padding: 1.2rem 1.4rem; color:#fff; display:flex; justify-content:space-between; align-items:flex-end; }
.verdict.approve .head { background: linear-gradient(120deg, var(--teal), var(--cyan)); }
.verdict.deny .head { background: linear-gradient(120deg, #6e3326, var(--rust)); }
.verdict .head small { font-family:'Geist Mono', monospace; font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; opacity:.85; }
.verdict .head b { display:block; font-size: 2.4rem; font-weight: 600; letter-spacing:-0.03em; line-height:1.05; }
.verdict .body { padding: 1rem 1.4rem 1.3rem; display:grid; grid-template-columns: 200px 1fr; gap: 1.2rem; align-items:center; }
.verdict .body p { margin:0; color: var(--muted); font-size:.93rem; line-height:1.5; }
.verdict .body p b { color: var(--deep); }
@media (max-width: 1100px) { .verdict .body { grid-template-columns: 1fr; justify-items:center; text-align:center; } }

/* reasons */
.list-tag { font-weight:600; font-size:.95rem; color: var(--deep); margin: 1.1rem 0 .2rem; display:flex; align-items:center; gap:.5rem; }
.list-tag i { width:10px; height:10px; border-radius:3px; display:inline-block; }
.push { display:grid; grid-template-columns: 11rem 1fr 3.2rem; gap:.75rem; align-items:center;
        padding:.5rem 0; border-top: 1px solid var(--line); font-size:.92rem; }
.push .name em { display:block; font-style:normal; color: var(--muted); font-size:.82rem; }
.push .track { width: 100%; height: 9px; background: var(--tint); border-radius: 99px; }
.push .bar { height: 9px; border-radius: 99px; }
.push .v { font-family:'Geist Mono', monospace; font-size:.8rem; color: var(--muted); text-align:right; }
.note { color: var(--muted); font-size: .86rem; }

/* one visible focus ring for every control */
a:focus-visible, button:focus-visible, input:focus-visible, [role="tab"]:focus-visible,
[role="combobox"]:focus-visible, [tabindex]:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--cyan) !important; outline-offset: 2px !important; }
.react-aria-TextField div:focus-within, .react-aria-ComboBox > div:focus-within { box-shadow: 0 0 0 2px var(--cyan) !important; }
</style>
""", unsafe_allow_html=True)

AGE = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]
LOAN_TYPE = {"1": "Conventional", "2": "FHA", "3": "VA", "4": "USDA"}
PURPOSE = {"1": "Home purchase", "31": "Refinance", "32": "Cash-out refinance", "2": "Home improvement", "4": "Other"}
LIEN = {"1": "First lien", "2": "Second lien"}
OCC = {"1": "Main home", "2": "Second home", "3": "Investment"}
BUILD = {"1": "Site-built", "2": "Manufactured"}
DTI_CHOICES = ["<20%", "20%-<30%", "30%-<36%"] + [str(i) for i in range(36, 50)] + ["50%-60%", ">60%"]


def _arc_point(f: float, r: float) -> tuple[float, float]:
    a = math.pi * (1 - f)
    return 100 + r * math.cos(a), 100 - r * math.sin(a)


def verdict_html(p_deny: float) -> str:
    """Decision card: coloured head, half-circle gauge of the denial probability with the cutoff marked."""
    denied = p_deny >= P.threshold()
    colour = "#964734" if denied else "#0FA4AF"
    x0, y0 = _arc_point(P.threshold(), 66)
    x1, y1 = _arc_point(P.threshold(), 94)
    gauge = f"""<svg viewBox="0 0 200 118" width="200" role="img" aria-label="Denial probability {p_deny:.0%}">
  <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#e3f1f4" stroke-width="16" stroke-linecap="round"/>
  <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="{colour}" stroke-width="16" stroke-linecap="round"
        pathLength="100" stroke-dasharray="{max(p_deny*100, 0.5):.1f} 100"/>
  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#003135" stroke-width="2.5"/>
  <text x="100" y="88" text-anchor="middle" font-size="30" font-weight="600" fill="#003135">{p_deny:.0%}</text>
  <text x="100" y="108" text-anchor="middle" font-size="10" fill="#4b6b70">denial probability</text>
</svg>"""
    return f"""
<div class="verdict {'deny' if denied else 'approve'}">
  <div class="head"><div><small>Model decision</small><b>{'Denied' if denied else 'Approved'}</b></div></div>
  <div class="body">{gauge}
    <p><b>{p_deny:.1%}</b> chance of denial.<br>Applications at <b>{P.threshold():.1%}</b> or above are
       denied: the dark tick on the dial.</p></div>
</div>"""


def push_html(contrib: pd.Series, shown: dict, n: int = 4) -> tuple[str, str]:
    """Two bar lists: what pushed toward denial, what pushed toward approval, each with its value."""
    scale = max(contrib.abs().max(), 1e-9)
    def rows(items, colour):
        if items.empty:
            return '<div class="note">Nothing pushed this way.</div>'
        return "".join(
            f'<div class="push"><span class="name">{P.LABELS.get(k, k)}'
            f'<em>{shown.get(k, "")}</em></span>'
            f'<div class="track"><div class="bar" style="width:{abs(v)/scale*100:.0f}%;background:{colour}"></div></div>'
            f'<span class="v">{v:+.2f}</span></div>' for k, v in items.items())
    deny = contrib[contrib < 0].sort_values().head(n)
    appr = contrib[contrib > 0].sort_values(ascending=False).head(n)
    return rows(deny, "#964734"), rows(appr, "#0FA4AF")


# ---------- first screen: header band ----------
stats = [("0.876", "ROC-AUC on the test set"), ("72%", "of its denials match the lender"),
         ("60%", "of real denials caught"), (f"{P.threshold():.1%}", "denial probability cutoff")]
st.markdown(f"""
<div class="band">
  <span class="eyebrow"><i></i>HMDA 2025 · LightGBM · 6,161,860 applications</span>
  <h1>Mortgage approval check for loan teams</h1>
  <p class="lead">Score one applicant or a whole CSV and see the reasons behind each decision. The model
  learned from 6,161,860 US mortgage decisions and ranked approved above denied correctly 87.6% of the
  time on 924,279 applications it never saw.</p>
  <div class="stats">{"".join(f'<div class="stat"><b>{n}</b><span>{t}</span></div>' for n, t in stats)}</div>
</div>""", unsafe_allow_html=True)

st.write("")
tab_one, tab_csv, tab_about = st.tabs(["One applicant", "CSV upload", "How the model decides"])

# ---------- one applicant ----------
with tab_one:
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.header("Applicant details", anchor=False)

        with st.container(border=True):
            st.markdown('<div class="card-tag"><i>01</i>Loan</div>', unsafe_allow_html=True)
            loan_amount = st.number_input("Loan amount ($)", 5_000, 5_000_000, 285_000, step=5_000)
            a, b = st.columns(2)
            purpose = a.selectbox("Loan purpose", list(PURPOSE), format_func=PURPOSE.get)
            loan_type = b.selectbox("Loan type", list(LOAN_TYPE), format_func=LOAN_TYPE.get)
            lien = a.selectbox("Lien position", list(LIEN), format_func=LIEN.get)
            term_years = b.selectbox("Loan term", [10, 15, 20, 25, 30, 40], index=4,
                                     format_func=lambda y: f"{y} years")

        with st.container(border=True):
            st.markdown('<div class="card-tag"><i>02</i>Applicant</div>', unsafe_allow_html=True)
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

        with st.container(border=True):
            st.markdown('<div class="card-tag"><i>03</i>Property</div>', unsafe_allow_html=True)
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
        "debt_to_income_ratio": dti if "%" in dti else f"{dti}%", "loan_term": f"{term_years} years",
        "loan_type": LOAN_TYPE[loan_type], "loan_purpose": PURPOSE[purpose], "lien_status": LIEN[lien],
        "occupancy_type": OCC[occupancy], "construction_method": BUILD[construction],
        "applicant_age": age, "state_code": state, "has_coapplicant": "yes" if coapp else "no",
        "income_missing": "yes" if no_income else "no",
        "loan_to_income": "n/a" if no_income else f"{loan_amount / (income_k * 1000):.1f}x income",
        "property_to_income": "n/a" if no_income else f"{property_value / (income_k * 1000):.1f}x income",
    }

    with right:
        st.header("Decision and reasons", anchor=False)
        st.markdown(verdict_html(p_deny), unsafe_allow_html=True)
        st.write("")
        deny_html, appr_html = push_html(contrib, shown)
        st.markdown('<div class="list-tag"><i style="background:#964734"></i>Pushed toward denial</div>' + deny_html, unsafe_allow_html=True)
        st.markdown('<div class="list-tag"><i style="background:#0FA4AF"></i>Pushed toward approval</div>' + appr_html, unsafe_allow_html=True)
        st.markdown('<p class="note">Bar length is the model\'s own SHAP value for that input. '
                    'Race, sex and ethnicity are never inputs.</p>', unsafe_allow_html=True)

# ---------- CSV upload ----------
with tab_csv:
    st.header("Score a CSV of applications", anchor=False)
    st.markdown(
        "One row per application, with these columns: " +
        ", ".join(f"`{c}`" for c in P.INPUT_COLUMNS) +
        ". Optional: `income_missing`, an ID column, and `approved` (1 or 0) if you know the real "
        "outcome, which adds an accuracy check. Codes follow HMDA, as in the template.")
    t1, t2, _ = st.columns([1, 1, 2])
    t1.download_button("Download the template", (ROOT / "data/sample/template.csv").read_bytes(),
                       "template.csv", "text/csv", icon=":material/download:", width="stretch")
    t2.download_button("Download 500 test applications",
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
        st.download_button("Download the results", out.to_csv(index=False).encode(),
                           "scored_applications.csv", "text/csv", type="primary", icon=":material/download:")

# ---------- how it decides ----------
with tab_about:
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

**The decision.** LightGBM with 3,874 trees gives a denial probability. At
{:.1%} or above the application is denied; the cutoff was picked on 924,279 validation applications
for the best balance between catching denials and not denying good applicants.
""".format(P.threshold()))
        st.markdown("**Strongest drivers** (mean absolute SHAP on 5,000 validation applications)")
        imp = pd.read_csv(ROOT / "reports/tables/shap_importance.csv", index_col=0).iloc[:, 0]
        imp.index = [P.LABELS.get(i, i) for i in imp.index]
        st.bar_chart(imp.head(10).sort_values(), horizontal=True, color="#0FA4AF", height=330)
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
are Black (8.3%), American Indian (8.2%), female (7.2%) or over 74 (10.6%) are wrongly denied more
often than White (5.1%) or 35-44 (4.3%) applicants.

**Limits.** Public HMDA data has no credit score, and the model copies what lenders decided, not
whether borrowers repaid. Use it to study decisions, not to make them.
""")
