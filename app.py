"""Mortgage approval check: five pages around the trained LightGBM model.

Run:  uv run streamlit run app.py   (from the project root)
Look: design-system.md (tokens in assets/style.css). Emerald + white, tangerine only for denial or risk.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src import predict as P

ROOT = Path(__file__).parent
GITHUB = "https://github.com/anshwadhwani0204/Mortgage-Approval-HMDA"
SAMPLE_ID = "APP-0244"     # denied just over the cutoff; its lender approved it (an honest false denial)
REASON_LIMIT = 500         # reason codes (SHAP, ~20 ms a row) for at most this many rows of a CSV
CHUNK = 50_000
FOOT = "Research model on public HMDA 2025 data. Not a lending decision."

st.set_page_config(page_title="Mortgage approval check", page_icon=":material/home:", layout="wide")
st.markdown(f"<style>{(ROOT / 'assets/style.css').read_text()}</style>", unsafe_allow_html=True)

AGE = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]
LOAN_TYPE = {"1": "Conventional", "2": "FHA", "3": "VA", "4": "USDA"}
PURPOSE = {"1": "Home purchase", "31": "Refinance", "32": "Cash-out refinance", "2": "Home improvement", "4": "Other"}
LIEN = {"1": "First lien", "2": "Second lien"}
OCC = {"1": "Main home", "2": "Second home", "3": "Investment"}
BUILD = {"1": "Site-built", "2": "Manufactured"}
DTI_CHOICES = ["<20%", "20%-<30%", "30%-<36%"] + [str(i) for i in range(36, 50)] + ["50%-60%", ">60%"]

ICON = {
    "x": '<svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M6 6l12 12"/><path d="M18 6L6 18"/></svg>',
    "ok": '<svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l5 5 9-10"/></svg>',
    "info": '<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0A6B50" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/></svg>',
    "out": '<svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17L17 7"/><path d="M8 7h9v9"/></svg>',
    "home": '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#9BE7C4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11l9-7 9 7"/><path d="M5 10v10h14V10"/></svg>',
}


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


@st.cache_data
def samples() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/sample/sample_applications.csv")


@st.cache_data
def test_metrics() -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports/tables/test_metrics.csv", index_col=0)


# ---------- inputs: one dict of widget values <-> a model row ----------
def dti_text(d: str) -> str:
    return d.replace("-", "–") if "%" in d else f"{d}%"


def dti_choice(x: float) -> str:
    """A numeric DTI from a file -> the HMDA choice the form offers."""
    if x < 20: return "<20%"
    if x < 30: return "20%-<30%"
    if x < 36: return "30%-<36%"
    if x < 50: return str(min(49, int(round(x))))
    return "50%-60%" if x <= 60 else ">60%"


def from_sample(r: pd.Series) -> dict:
    return dict(loan_amount=int(max(r.loan_amount, 5_000)), purpose=str(r.loan_purpose), loan_type=str(r.loan_type),
                lien=str(r.lien_status), term=int(np.clip(r.loan_term, 12, 480)),
                income=int(np.clip(r.income * 1000, 1_000, 10_000_000)), no_income=bool(r.income_missing),
                dti=dti_choice(float(r.debt_to_income_ratio)), age=str(r.applicant_age), coapp=bool(r.has_coapplicant),
                property_value=int(max(r.property_value, 10_000)), state=str(r.state_code), occ=str(r.occupancy_type),
                build=str(r.construction_method), auto_ltv=False,
                ltv=float(np.clip(round(r.combined_loan_to_value_ratio, 1), 1.0, 250.0)))


def to_row(v: dict) -> pd.DataFrame:
    return pd.DataFrame([dict(
        loan_amount=v["loan_amount"], income=np.nan if v["no_income"] else v["income"] / 1000,
        property_value=v["property_value"], combined_loan_to_value_ratio=v["ltv"], debt_to_income_ratio=v["dti"],
        loan_term=v["term"], loan_type=v["loan_type"], loan_purpose=v["purpose"], lien_status=v["lien"],
        occupancy_type=v["occ"], construction_method=v["build"], applicant_age=v["age"], state_code=v["state"],
        has_coapplicant=int(v["coapp"]), income_missing=int(v["no_income"]))])


def shown_values(v: dict) -> dict:
    """The value each reason refers to, as entered."""
    inc = None if v["no_income"] else v["income"]
    return {"loan_amount": f"${v['loan_amount']:,.0f}", "income": "not reported" if inc is None else f"${inc:,.0f}",
            "property_value": f"${v['property_value']:,.0f}", "combined_loan_to_value_ratio": f"{v['ltv']:.1f}%",
            "debt_to_income_ratio": dti_text(v["dti"]), "loan_term": f"{v['term']} months",
            "loan_type": LOAN_TYPE[v["loan_type"]], "loan_purpose": PURPOSE[v["purpose"]], "lien_status": LIEN[v["lien"]],
            "occupancy_type": OCC[v["occ"]], "construction_method": BUILD[v["build"]], "applicant_age": v["age"],
            "state_code": v["state"], "has_coapplicant": "yes" if v["coapp"] else "no",
            "income_missing": "yes" if v["no_income"] else "no",
            "loan_to_income": "n/a" if inc is None else f"{v['loan_amount'] / inc:.1f}×",
            "property_to_income": "n/a" if inc is None else f"{v['property_value'] / inc:.1f}×"}


def score_one(v: dict) -> tuple[float, pd.Series]:
    res = P.score(to_row(v))
    return float(res["denial_probability"].iloc[0]), res.attrs["contributions"].iloc[0]


def flips(v: dict, denied: bool) -> list[tuple[str, float]]:
    """Smallest single change to debt-to-income, loan amount or co-applicant that flips the decision
    (a counterfactual, after Wachter et al. 2017), with its new denial probability. One batch, no SHAP."""
    cands, labels = [], []
    def add(change: dict, label: str):
        c = dict(v, **change)
        if v["auto_ltv"] and "loan_amount" in change:
            c["ltv"] = round(c["loan_amount"] / c["property_value"] * 100, 1)
        cands.append(to_row(c)); labels.append(label)
    i = DTI_CHOICES.index(v["dti"])
    for d in (DTI_CHOICES[:i][::-1] if denied else DTI_CHOICES[i + 1:]):
        add({"dti": d}, f"Debt-to-income {dti_text(d)}")
    for s in ([-s for s in range(5, 55, 5)] if denied else list(range(5, 105, 5))):
        amt = round(v["loan_amount"] * (1 + s / 100) / 1000) * 1000
        add({"loan_amount": amt}, f"Loan ${amt:,.0f} ({s:+d}%)".replace("-", "−"))
    if denied and not v["coapp"]:
        add({"coapp": True}, "A co-applicant on the loan")
    res = P.score(pd.concat(cands, ignore_index=True), reasons=False)
    out, seen = [], set()
    for lab, dec, p in zip(labels, res["decision"], res["denial_probability"]):
        kind = lab.split(" ")[0]
        if (dec == "Approved") == denied and kind not in seen:     # first (smallest) flip of each kind
            seen.add(kind); out.append((lab, float(p)))
    return out


# ---------- decision panel pieces (shared by Overview and Workbench) ----------
def decision_head(title: str, sub: str, p: float) -> str:
    cut = P.threshold()
    denied = p >= cut
    gap = abs(p - cut) * 100
    badge = (f'<span class="badge deny">{ICON["x"]}Denied</span>' if denied
             else f'<span class="badge ok">{ICON["ok"]}Approved</span>')
    return (f'<div class="ch"><div><h2>{title}</h2><p>{sub}</p></div><div class="right">'
            f'<span><b>{p:.1%}</b> chance of denial · {gap:.1f} points {"over" if denied else "under"} '
            f'the {cut:.1%} cutoff</span>{badge}</div></div>')


def truth_note(approved: int, p: float) -> str:
    denied = p >= P.threshold()
    acc = test_metrics().loc["LightGBM", "accuracy"]
    verdict = ("The model agrees." if bool(approved) != denied else
               "This one is a false denial;" if approved else "This one is a missed denial;")
    tail = f" the model gets {acc:.0%} of test applications right." if verdict.endswith(";") else ""
    return (f'<p class="note">{ICON["info"]}<span>Lender\'s real decision: <b>{"approved" if approved else "denied"}'
            f'</b>. {verdict}{tail}</span></p>')


def strip(p: float) -> str:
    cut, x = P.threshold() * 100, p * 100
    color = "var(--tangerine)" if p >= P.threshold() else "var(--emerald)"
    ticks = "".join(f'<div class="tick" style="left:{t}%"></div>' for t in range(10, 100, 10))
    return f"""<div class="strip" aria-hidden="true">
<div class="tagrow"><span class="tag" style="left:{min(max(x, 4), 96):.1f}%">{x:.1f}%</span></div>
<div class="bed"><div class="az" style="width:{cut:.1f}%"></div><div class="dz"></div>{ticks}
<div class="cut" style="left:{cut:.1f}%"></div><div class="needle" style="left:{x:.1f}%;background:{color}"></div></div>
<div class="scale"><span class="s0">0%</span><span class="a" style="left:{cut / 2:.1f}%">Approve</span>
<span class="c" style="left:{cut:.1f}%">cutoff {cut:.1f}</span><span class="d" style="left:{(100 + cut) / 2:.1f}%">Deny</span>
<span class="s1">100%</span></div></div>"""


def facts(v: dict) -> str:
    income = "not reported" if v["no_income"] else f"${v['income']:,.0f}"
    rows = [("Loan", f"${v['loan_amount']:,.0f} · {LOAN_TYPE[v['loan_type']]} {PURPOSE[v['purpose']].lower()}"),
            ("Income", income), ("Debt-to-income", dti_text(v["dti"])),
            ("Loan-to-value", f"{v['ltv']:.0f}% · {v['state']}")]
    return ('<div><p class="lbl">Application</p><dl class="facts">' +
            "".join(f"<div><dt>{k}</dt><dd>{val}</dd></div>" for k, val in rows) + "</dl></div>")


def reasons(contrib: pd.Series, shown: dict, denied: bool) -> str:
    """Top three inputs pushing toward the decision, plus the biggest push the other way."""
    side = contrib[contrib < 0].sort_values() if denied else contrib[contrib > 0].sort_values(ascending=False)
    top = side.head(3)
    scale = max(top.abs().max(), 1e-9)
    color = "var(--tangerine)" if denied else "var(--emerald)"
    rows = "".join(
        f'<div><div class="top"><span>{P.LABELS.get(k, k)} <b>{shown.get(k, "")}</b></span>'
        f'<span class="v">{f"{v:+.2f}".replace("-", "−")}</span></div><div class="trk"><div class="fill" '
        f'style="width:{abs(v) / scale * 100:.0f}%;background:{color}"></div></div></div>' for k, v in top.items())
    other = contrib[contrib > 0] if denied else contrib[contrib < 0]
    note = ""
    if len(other):
        k = other.abs().idxmax()
        note = (f'<p class="small">SHAP effect in log-odds. Biggest push toward {"approval" if denied else "denial"}: '
                f'{P.LABELS.get(k, k).lower()} ({shown.get(k, "")}, {other[k]:+.2f}).</p>')
    title = "What pushed it toward denial" if denied else "What pushed it toward approval"
    return f'<div><p class="lbl">{title}</p><div class="reasons">{rows}</div>{note}</div>'


def flips_html(changes: list[tuple[str, float]], denied: bool) -> str:
    title = "Approved instead with" if denied else "Denied instead with"
    if not changes:
        body = ('<p class="flips-none">No single change to debt-to-income, loan amount'
                f'{" or a co-applicant" if denied else ""} flips this decision.</p>')
    else:
        body = '<div class="flips">' + "".join(
            f'<div><span>{lab}</span><span class="p {"deny" if p >= P.threshold() else "ok"}">{p:.1%}</span></div>'
            for lab, p in changes) + "</div>"
    return f'<div><p class="lbl">{title}</p>{body}</div>'


def skeleton(title: str) -> str:
    cols = "".join('<div style="display:grid;gap:12px"><div class="sk" style="height:12px;width:60%"></div>'
                   '<div class="sk" style="height:16px"></div><div class="sk" style="height:16px"></div></div>'
                   for _ in range(3))
    return (f'<div class="ch"><div><h2>{title}</h2><p>Loading the model…</p></div>'
            '<div class="sk" style="width:110px;height:36px;border-radius:999px"></div></div>'
            '<div class="sk" style="height:48px;margin-top:32px"></div>'
            f'<div class="trio">{cols}</div><p class="small">The first visit can take a few seconds while the app '
            'wakes up. The rest of the page is ready to read.</p>')


def error_block(title: str, body: str) -> str:
    return (f'<div class="err" role="alert"><span class="ic" aria-hidden="true"><svg width="18" height="18" '
            'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round">'
            f'<path d="M12 7v6"/><path d="M12 17h.01"/></svg></span><div><h3>{title}</h3><p>{body}</p></div></div>')


def page_header(eyebrow: list[str], title: str, lead: str, right: str = "") -> None:
    eb = ' <i>/</i> '.join(f"<span>{e}</span>" for e in eyebrow)
    html(f'<div class="ph{"" if right else " solo"}"><div><p class="eyebrow">{eb}</p><h1>{title}</h1>'
         f'<p class="lead">{lead}</p></div>{right}</div>')


def next_link(page, label: str) -> None:
    with st.container(key="next", width="content"):
        st.page_link(page, label=label, icon=":material/arrow_forward:", icon_position="right")


# ---------- pages ----------
def overview() -> None:
    m = test_metrics().loc["LightGBM"]
    figs = f"""<div><dl class="figs">
<div><dt>ROC-AUC</dt><dd class="n">{m['ROC-AUC']:.3f}</dd><dd class="b">random 0.500</dd></div>
<div><dt>PR-AUC, denials</dt><dd class="n">{m['PR-AUC (denied)']:.3f}</dd><dd class="b">random 0.182 <span class="x">4×</span></dd></div>
<div><dt>F1, denials</dt><dd class="n">{m['F1 (denied)']:.3f}</dd><dd class="b">random 0.308</dd></div></dl>
<p class="figs-note" style="margin-top:20px">Measured on 924,279 applications the model never saw. Public HMDA data has
no credit scores, which caps every model trained on it.</p></div>"""
    page_header(["HMDA 2025", "6,161,860 applications", "LightGBM"],
                "Predicts mortgage approvals from 6.16 million real US applications.",
                "Every decision comes with its top reasons and the smallest change that would flip it.", figs)

    with st.container(key="card-sample"):
        slot = st.empty()
        slot.markdown(skeleton("Sample applicant, scored live"), unsafe_allow_html=True)
        try:
            r = samples().set_index("application_id").loc[SAMPLE_ID]
            v = from_sample(r)
            p, contrib = score_one(v)
            denied = p >= P.threshold()
            changes = flips(v, denied)
        except Exception:      # model file missing or unreadable: say so, keep the rest of the page
            slot.markdown('<div class="ch"><div><h2>Sample applicant, scored live</h2>'
                          f'<p>{SAMPLE_ID} from the held-out test set</p></div></div>' +
                          error_block("The live example isn't available right now",
                                      "The model file couldn't be loaded, so nothing can be scored. The results, "
                                      "model comparison and method pages still work."), unsafe_allow_html=True)
            if st.button("Try again", type="primary"):
                st.rerun()
        else:
            slot.markdown(decision_head("Sample applicant, scored live", f"{SAMPLE_ID} from the held-out test set", p)
                          + truth_note(int(r.approved), p) + strip(p)
                          + f'<div class="trio">{facts(v)}{reasons(contrib, shown_values(v), denied)}'
                          f'{flips_html(changes, denied)}</div>', unsafe_allow_html=True)
            with st.container(key="ctarow", horizontal=True, vertical_alignment="center",
                              horizontal_alignment="distribute"):
                html("<p>Change any of the 17 inputs and re-score this applicant, or try your own.</p>")
                with st.container(key="cta-overview", width="content"):
                    st.page_link(PAGES["workbench"], label="Open in the workbench", icon=":material/arrow_forward:",
                                 icon_position="right")

    with st.container(key="linkgrid", horizontal=True, gap=None):
        for i, (k, desc) in enumerate([("workbench", "Score any applicant and see why"),
                                       ("comparison", "LightGBM vs random forest vs logistic regression"),
                                       ("method", "SHAP drivers and a fair-lending audit"),
                                       ("batch", "Upload a CSV of applications")], 1):
            with st.container(key=f"lg-{k}"):
                html(f'<span class="num">0{i}</span>')
                st.page_link(PAGES[k], label=f"{PAGES[k].title} →")
                html(f'<p class="desc">{desc}</p>')


def load_into_form(v: dict, sample_id: str | None, approved: int | None) -> None:
    for k, val in v.items():
        st.session_state[f"w_{k}"] = val
    st.session_state.loaded = (sample_id, approved, v)


def load_random() -> None:
    d = samples()
    r = d.sample(1).iloc[0]
    load_into_form(from_sample(r), r.application_id, int(r.approved))


def load_default() -> None:
    r = samples().set_index("application_id").loc[SAMPLE_ID]
    load_into_form(from_sample(r), SAMPLE_ID, int(r.approved))


def workbench() -> None:
    if "w_loan_amount" not in st.session_state:
        load_default()
    page_header(["Workbench", "one applicant"], "Score one applicant and see why.",
                "Inputs on the left. The decision, its reasons and the smallest change that would flip it on "
                "the right. It re-scores as you type.")

    with st.container(horizontal=True, gap="small"):
        st.button("Load another sample", icon=":material/shuffle:", on_click=load_random)
        st.button(f"Reset to {SAMPLE_ID}", icon=":material/restart_alt:", on_click=load_default)
    st.write("")

    left, right = st.columns([1, 1.15], gap="large")
    with left, st.container(key="card-form"):
        sid, approved, loaded = st.session_state.loaded
        html('<div class="ch"><div><h2>Application</h2><p>17 inputs, as HMDA reports them</p></div></div>')
        html('<div class="grp first"><b>Loan</b><span>what they are borrowing</span></div>')
        st.number_input("Loan amount ($)", 5_000, 5_000_000, step=5_000, key="w_loan_amount")
        a, b = st.columns(2)
        a.selectbox("Loan purpose", list(PURPOSE), format_func=PURPOSE.get, key="w_purpose")
        b.selectbox("Loan type", list(LOAN_TYPE), format_func=LOAN_TYPE.get, key="w_loan_type")
        a.selectbox("Lien position", list(LIEN), format_func=LIEN.get, key="w_lien")
        b.number_input("Loan term (months)", 12, 480, step=12, key="w_term")

        html('<div class="grp"><b>Borrower</b><span>who is borrowing</span></div>')
        a, b = st.columns(2)
        a.number_input("Yearly income ($)", 1_000, 10_000_000, step=5_000, key="w_income",
                       disabled=st.session_state.w_no_income)
        b.selectbox("Debt-to-income", DTI_CHOICES, key="w_dti",
                    help="Monthly debt payments as a share of monthly income, as HMDA reports it.")
        a.selectbox("Applicant age", AGE, key="w_age")
        b.selectbox("State", P.categories()["state_code"], key="w_state")
        a.toggle("Co-applicant on the loan", key="w_coapp")
        b.toggle("Income not reported", key="w_no_income", help="Streamline refinances often skip income checks.")
        if st.session_state.w_dti in ("50%-60%", ">60%"):
            html('<p class="note">' + ICON["info"] + '<span>Above 49% the denial risk jumps. In the real data denials '
                 'rise from 11.5% at 49% to 31.5% at 50–60%: 50% is a common lender limit, and HMDA reports anything '
                 'above 49% only as a range.</span></p>')

        html('<div class="grp"><b>Property</b><span>what secures the loan</span></div>')
        a, b = st.columns(2)
        a.number_input("Property value ($)", 10_000, 20_000_000, step=5_000, key="w_property_value")
        b.selectbox("Occupancy", list(OCC), format_func=OCC.get, key="w_occ")
        a.selectbox("Construction", list(BUILD), format_func=BUILD.get, key="w_build")
        st.toggle("Calculate loan-to-value from the loan and property", key="w_auto_ltv")
        if st.session_state.w_auto_ltv:
            st.session_state.w_ltv = round(st.session_state.w_loan_amount / st.session_state.w_property_value * 100, 1)
            html(f'<p class="small">Combined loan-to-value: <b>{st.session_state.w_ltv:.1f}%</b></p>')
        else:
            st.number_input("Combined loan-to-value (%)", 1.0, 250.0, step=0.5, key="w_ltv",
                            help="All loans on the property divided by its value.")

    v = {k: st.session_state[f"w_{k}"] for k in loaded}
    unchanged = v == loaded
    with right, st.container(key="card-result"):
        try:
            p, contrib = score_one(v)
            denied = p >= P.threshold()
            changes = flips(v, denied)
        except Exception:
            html('<div class="ch"><div><h2>Decision</h2></div></div>' +
                 error_block("This applicant can't be scored right now",
                             "The model file couldn't be loaded. The results, comparison and method pages still work."))
            return
        shown = shown_values(v)
        sub = f"{sid} from the held-out test set" if unchanged and sid else "Your inputs"
        html(decision_head("Decision", sub, p) + (truth_note(approved, p) if unchanged and approved is not None else "")
             + strip(p) + f'<div class="trio one">{reasons(contrib, shown, denied)}{flips_html(changes, denied)}</div>')
        st.write("")
        with st.expander("All inputs and their effect"):
            full = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
            st.dataframe(pd.DataFrame({"Input": [P.LABELS.get(k, k) for k in full.index],
                                       "Value": [shown.get(k, "") for k in full.index], "Effect": full.values}),
                         hide_index=True, width="stretch",
                         column_config={"Effect": st.column_config.NumberColumn(format="%+.2f")})
            st.caption("Effect is the SHAP value in log-odds: negative pushes toward denial, positive toward "
                       "approval. Race, sex and ethnicity are never inputs.")
    next_link(PAGES["comparison"], "Compare the three models")


def comparison() -> None:
    res = test_metrics()
    page_header(["Model comparison", "924,279 unseen applications"],
                "LightGBM beats both challengers, and all three far beat a random guess.",
                "Same data, same split, same test set. The app uses LightGBM; the random forest and logistic "
                "regression are there to check that choice.")
    base = {"ROC-AUC": 0.5, "PR-AUC (denied)": 0.182, "F1 (denied)": 0.182 * 2 / 1.182}   # 18.2% denial rate
    meaning = {"ROC-AUC": "How often a denied applicant is ranked riskier than an approved one.",
               "PR-AUC (denied)": "How well the model finds denials, the rare 18% of applications.",
               "F1 (denied)": "The balance between catching denials and not denying good applicants."}
    names = {"PR-AUC (denied)": "PR-AUC, denials", "F1 (denied)": "F1, denials", "ROC-AUC": "ROC-AUC"}
    order = ["Logistic regression", "Random forest", "LightGBM"]
    blocks = ""
    for metric in ["ROC-AUC", "PR-AUC (denied)", "F1 (denied)"]:
        rows = ""
        for model in order:
            val = res.loc[model, metric]
            used = model == "LightGBM"
            rows += (f'<div class="row" title="{model}: {val:.3f} (random guess {base[metric]:.3f})">'
                     f'<span class="nm{"" if used else " dim"}">{model}{" (used)" if used else ""}</span>'
                     f'<div class="trk"><div class="fill" style="width:{val * 100:.1f}%;background:'
                     f'{"var(--emerald)" if used else "#8DB9A8"}"></div><div class="base" style="left:{base[metric] * 100:.1f}%">'
                     f'</div></div><span class="val">{val:.3f}</span></div>')
        blocks += (f'<div class="mrow"><div><h3>{names[metric]}</h3><p class="m">{meaning[metric]}</p></div>'
                   f'<div class="bars">{rows}</div></div>')

    with st.container(key="card-compare"):
        html('<div class="ch"><div><h2>Three models, one test set</h2><p>Bars run from 0 to 1. The black tick is a '
             f'random guess.</p></div></div><div class="cmp">{blocks}</div><div class="legend"><span><i style="background:'
             'var(--emerald)"></i>LightGBM, used by the app</span><span><i style="background:#8DB9A8"></i>Challengers'
             '</span><span><i class="t"></i>Random guess</span></div>')
        st.write("")
        with st.expander("Show as a table"):
            tbl = res.loc[order, ["ROC-AUC", "PR-AUC (denied)", "F1 (denied)", "precision (denied)", "recall (denied)"]]
            tbl.loc["Random guess"] = [0.5, 0.182, base["F1 (denied)"], 0.182, 1.0]
            st.dataframe(tbl, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f") for c in tbl.columns})

    with st.container(key="card-why"):
        html("""<div class="ch"><div><h2>Why about 0.7 is a good result here</h2>
<p>The ceiling comes from the data, not the model</p></div></div><div class="trio two" style="margin-top:24px">
<div class="prose"><p>A random guess scores <b>0.18</b> PR-AUC, because 18% of applications are denied. LightGBM scores
<b>0.73</b>, four times better.</p><p>Public HMDA data has no credit score, credit history, assets or employment, and
those are the main reasons lenders deny loans. Many denials also come from paperwork or appraisal problems the data
never shows.</p></div>
<div class="prose"><p>So with only what is public, the gap over the baseline is what counts, and every model here is
capped by the same missing information.</p><p>LightGBM wins on every metric. Training the random forest on all 4.3M
rows, the same as LightGBM, shows the gap comes from the method, not from more data.</p></div></div>""")
    next_link(PAGES["method"], "See how LightGBM decides")


def method() -> None:
    page_header(["How it decides", "LightGBM, 4,350 trees"],
                "No race, sex or ethnicity goes in, and every group passes the 4/5ths rule.",
                "What the model uses, what drives its decisions, and how it treats different groups on the test set.")
    with st.container(key="card-inputs"):
        html(f"""<div class="ch"><div><h2>What the model looks at</h2><p>17 inputs from the public HMDA record</p></div></div>
<div class="trio" style="margin-top:24px">
<div class="prose"><p class="lbl">Used</p><p>Loan amount, purpose, type, lien position and term; yearly income and
debt-to-income; property value, combined loan-to-value, occupancy and construction; applicant age, state, a
co-applicant, whether income was reported; and two ratios built from these, loan to income and property to income.</p></div>
<div class="prose"><p class="lbl">Never used</p><p><b>Race, sex and ethnicity</b>, kept aside for the fairness check
below. <b>Interest rate, fees and denial reasons</b>, which only exist after a decision. <b>Whether DTI or
loan-to-value was blank</b>, because lenders leave those blank after denying early, so the blank gives the answer away.</p></div>
<div class="prose"><p class="lbl">The decision</p><p>LightGBM gives a denial probability. At <b>{P.threshold():.1%}</b>
or above the application is denied. The cutoff was picked on 924,279 validation applications for the best balance
between catching denials and not denying good applicants.</p></div></div>""")

    imp = pd.read_csv(ROOT / "reports/tables/shap_importance.csv", index_col=0).iloc[:, 0].head(10)
    top = imp.max()
    rows = "".join(f'<div class="row" title="{P.LABELS.get(k, k)}: mean |SHAP| {v:.3f}"><span class="nm">'
                   f'{P.LABELS.get(k, k)}</span><div class="trk"><div class="fill" style="width:{v / top * 100:.0f}%;'
                   f'background:var(--emerald)"></div></div><span class="val">{v:.2f}</span></div>' for k, v in imp.items())
    with st.container(key="card-drivers"):
        html('<div class="ch"><div><h2>Strongest drivers</h2><p>Mean absolute SHAP value on 5,000 validation '
             f'applications, in log-odds</p></div></div><div class="bars" style="margin-top:28px;max-width:760px">{rows}</div>'
             '<style>.st-key-card-drivers .bars .row{grid-template-columns:200px minmax(0,1fr) 48px}</style>')

    with st.container(key="card-fair"):
        html('<div class="ch"><div><h2>Fairness on the test set</h2><p>Model approval rate, disparate impact against '
             'the largest group, and good applicants wrongly denied</p></div></div>'
             '<p class="note">' + ICON["info"] + '<span>Every group stays above the 0.8 disparate-impact line. Error rates '
             'still differ: good applicants who are Black (10.0%), American Indian (9.3%), female (8.8%) or over 74 '
             '(14.0%) are wrongly denied more often than White (6.1%), male (7.0%) or 35–44 (4.9%) applicants.</span></p>')
        st.write("")
        rows = []
        for f, label in [("derived_race", "Race"), ("derived_sex", "Sex"), ("applicant_age", "Age")]:
            t = pd.read_csv(ROOT / f"reports/tables/fairness_{f}.csv", index_col=0)
            for g in t.index[:5]:
                rows.append({"Attribute": label, "Group": g, "Model approval": t.loc[g, "predicted approval %"] / 100,
                             "Disparate impact": t.loc[g, "disparate impact"],
                             "Good applicants denied": t.loc[g, "false denial %"] / 100})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420, column_config={
            "Model approval": st.column_config.NumberColumn(format="percent"),
            "Good applicants denied": st.column_config.NumberColumn(format="percent"),
            "Disparate impact": st.column_config.NumberColumn(format="%.3f")})
        html('<p class="small"><b>Limits.</b> Public HMDA data has no credit score, and the model copies what lenders '
             'decided, not whether borrowers repaid. Use it to study decisions, not to make them.</p>')
    next_link(PAGES["workbench"], "Try it in the workbench")


def batch() -> None:
    page_header(["Batch scoring", "CSV"], "Score a whole file of applications at once.",
                f"One row per application. Every row gets a decision; the first {REASON_LIMIT} also get their top "
                "reasons.")
    with st.container(key="card-upload"):
        html('<div class="ch"><div><h2>Upload a CSV</h2><p>Codes follow HMDA, as in the template</p></div></div>')
        st.write("")
        st.markdown("Columns: " + ", ".join(f"`{c}`" for c in P.INPUT_COLUMNS) +
                    ". Optional: `income_missing`, an ID column, and `approved` (1 or 0) if you know the real "
                    "outcome, which adds an accuracy check.")
        with st.container(horizontal=True, gap="small"):
            st.download_button("Template CSV", (ROOT / "data/sample/template.csv").read_bytes(),
                               "template.csv", "text/csv", icon=":material/download:")
            st.download_button("500 test applications", (ROOT / "data/sample/sample_applications.csv").read_bytes(),
                               "sample_applications.csv", "text/csv", icon=":material/download:")
        up = st.file_uploader("Upload a CSV", type=["csv"])

    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:   # unreadable file: say so, keep the page working
        with st.container(key="card-err"):
            html(error_block("That file couldn't be read as CSV", str(e)))
        return
    problems = P.validate(df)
    if problems:
        with st.container(key="card-err"):
            html(error_block("The file can't be scored yet", "Fix these and upload it again:") +
                 '<ul class="prose" style="margin:12px 0 0 52px">' + "".join(f"<li>{p}</li>" for p in problems) + "</ul>")
        return

    with st.container(key="card-results"):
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

        n, n_den = len(out), int((out["decision"] == "Denied").sum())
        stats = [("Applications", f"{n:,}", ""), ("Approved", f"{n - n_den:,}", f"{(n - n_den) / n:.1%}"),
                 ("Denied", f"{n_den:,}", f"{n_den / n:.1%}"),
                 ("Mean denial probability", f"{out['denial_probability'].mean():.1%}", "")]
        if "approved" in df.columns and df["approved"].isin([0, 1]).all():
            real, pred = 1 - df["approved"].astype(int), (out["decision"] == "Denied").astype(int)
            stats += [("Matches the lender", f"{(real == pred).mean():.1%}", ""),
                      ("Denials that were real", f"{precision_score(real, pred, zero_division=0):.1%}", ""),
                      ("Real denials caught", f"{recall_score(real, pred, zero_division=0):.1%}", "")]
            if real.nunique() == 2:
                stats.append(("ROC-AUC", f"{roc_auc_score(df['approved'], 1 - out['denial_probability']):.3f}", ""))
        cells = "".join(f'<div><dt>{k}</dt><dd class="mono">{val}</dd><dd class="s">{s}</dd></div>' for k, val, s in stats)
        html('<div class="ch"><div><h2>Results</h2><p>' + ("Second row: against the real outcomes in your file"
             if len(stats) > 4 else "Add an approved column to check against real outcomes") + '</p></div></div>'
             f'<dl class="stats">{cells}</dl>')
        st.write("")

        table = out.copy()
        first = [c for c in table.columns if c not in ("decision", "denial_probability", "top_reasons")]
        table = table[first[:1] + ["decision", "denial_probability", "top_reasons"] + first[1:]]
        if len(table) <= 20_000:   # colouring every cell is slow on very large files
            floats = [c for c in table.select_dtypes("float").columns if c != "denial_probability"]
            table = table.style.format(precision=1, subset=floats).map(
                lambda v: "color:#9A4A06;font-weight:600" if v == "Denied" else "color:#0A6B50;font-weight:600",
                subset=["decision"])
        else:
            st.caption("Large file: decisions are not coloured, to keep the table fast.")
        if len(df) > REASON_LIMIT:
            st.caption(f"Reasons are listed for the first {REASON_LIMIT:,} rows; every row has a decision.")
        st.dataframe(table, width="stretch", height=min(460, 38 + 35 * n), hide_index=True, column_config={
            "denial_probability": st.column_config.ProgressColumn("Denial probability", format="percent",
                                                                  min_value=0.0, max_value=1.0),
            "decision": st.column_config.TextColumn("Decision"),
            "top_reasons": st.column_config.TextColumn("Top reasons toward denial", width="large")})
        st.download_button("Download results", out.to_csv(index=False).encode(), "scored_applications.csv",
                           "text/csv", type="primary", icon=":material/download:")


# ---------- navigation: Streamlit's own menu hidden, drawn as the design's pill nav ----------
PAGES = {"overview": st.Page(overview, title="Overview", default=True),
         "workbench": st.Page(workbench, title="Workbench", url_path="workbench"),
         "comparison": st.Page(comparison, title="Model comparison", url_path="comparison"),
         "method": st.Page(method, title="How it decides", url_path="how-it-decides"),
         "batch": st.Page(batch, title="Batch scoring", url_path="batch")}
current = st.navigation(list(PAGES.values()), position="hidden")

with st.container(key="topnav", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
    with st.container(horizontal=True, vertical_alignment="center", gap="large", width="content"):
        html(f'<span class="brand">{ICON["home"]}Mortgage Approval Check</span>')
        with st.container(key="navtrack", horizontal=True, gap=None, width="content"):
            for k, pg in PAGES.items():
                with st.container(key=f"nav-{k}", width="content"):
                    st.page_link(pg)
    html(f'<a class="gh" href="{GITHUB}" target="_blank" rel="noopener">View code on GitHub {ICON["out"]}</a>')
active = next(k for k, pg in PAGES.items() if pg.title == current.title)
html(f"<style>.st-key-nav-{active} [data-testid='stPageLink-NavLink']{{background:#fff}}"
     f".st-key-nav-{active} [data-testid='stPageLink-NavLink'] p{{color:var(--ink)!important}}</style>")

current.run()
html(f'<div class="foot"><span>{FOOT}</span><span>Built with LightGBM, SHAP and Streamlit</span></div>')
