# Design brief — Mortgage Approval Check (UI redesign)

Self-contained handoff for phase 3 (UI). Full detail is in `requirements.md` and `ux-brief.md`.

## Product
A Streamlit app (`app.py`) that scores US mortgage applications with a LightGBM model trained on 6,161,860 HMDA 2025 applications.
- It shows the decision, the denial probability against a 66.3% cutoff, SHAP reasons, and what would change the decision.
- It also explains the method and fairness, compares three models, and scores CSV files.
- It's a portfolio project for data science and finance roles, deployed on Streamlit Community Cloud.
- The redesign reworks the look and layout only. The model and features stay the same.

**Problem statement:** A recruiter skimming portfolios needs a way to understand what this mortgage model is and how good it is in about 30 seconds, then see it work, because a generic-looking demo gets closed before the depth is noticed.

## Primary user and context
Recruiters and hiring managers for data science and finance roles, on a desktop or laptop, with many links to review. Technical interviewers are a secondary audience (comparison, fairness, batch scoring).

## Concept
**Model dossier with a workbench.** A multi-page app organized like a model registry entry, plus a two-panel scoring workbench.
**Mental model:** "the documentation page of a production model, with a live demo."

## Core flows (condensed)
1. **Understand:** Overview → headline → 3 metrics next to their baselines → an already-scored sample decision card.
2. **Score:** "Open in the workbench" → sample preloaded and scored → edit inputs → Score application → decision, probability bar with cutoff, top reasons, what would change it.
   - Load another sample or Reset.
   - Inline field errors; the last result stays on screen.
3. **Compare:** table of 3 models + random guess × ROC-AUC, PR-AUC, F1 → chart → "why ~0.7 is good" note.
4. **How it decides:** inputs used and never used → top 10 SHAP drivers → fairness table + finding → limits.
5. **Batch:** template or 500 test applications → upload → validate → summary + accuracy → table → download.
   - Errors list the exact problems.

## Navigation and screens (journey order)
**Global:**
- Top navigation (`st.navigation`, position top): Overview · Workbench · Model comparison · How it decides · Batch scoring.
- "View code on GitHub" link on the right (https://github.com/anshwadhwani0204/Mortgage-Approval-HMDA).
- Footer on every page: "Research model on public HMDA 2025 data. Not a lending decision."

**Contextual:** each page ends with a link to the next page.

| Screen | Key / supporting | Primary action | Content priority |
|---|---|---|---|
| **Overview (hero)** | Key | Open in the workbench | 1. Headline: what it does. 2. Scale: 6,161,860 applications, HMDA 2025. 3. Metrics next to baselines: ROC-AUC 0.872 (random 0.5), PR-AUC 0.727 (random 0.18), F1 0.644. 4. Sample decision card (denied, near the cutoff): decision, probability, top 3 reasons. 5. "What's inside": 4 link cards. 6. Limits line |
| Workbench | Key | Score application | Left: inputs grouped as Loan / Borrower / Property. Right: 1. decision badge. 2. probability bar with cutoff marker. 3. top reasons. 4. what would change it. 5. full effects (collapsed) |
| Model comparison | Supporting | See how LightGBM decides → | 1. Finding headline. 2. Table with random baseline. 3. Chart. 4. Metric meanings. 5. Why ~0.7 is good |
| How it decides | Supporting | Try it in the workbench → | 1. Inputs used / never used. 2. Top drivers. 3. Fairness + finding. 4. Limits |
| Batch scoring | Key (technical) | Upload CSV | Upload, format help, downloads; after scoring: summary, accuracy, table, Download results |

**States to design:**
- Loading skeleton for the sample card and Workbench result.
- Inline field errors.
- A note when blank fields are filled with defaults.
- Batch: empty, scoring progress, error list, success.

## Hero screen to design first
**Overview.** The first 30 seconds decide everything for the primary user, and it contains the decision card the Workbench reuses.

## UX principles
1. Story before controls.
2. No number without context (baseline, unit or meaning).
3. Tangerine means risk, nothing else.
4. One topic and one primary action per page.
5. Honest by default: limits sit next to results.

**Voice:** plain English, short sentences, specific numbers, no hype, "the model" not "AI".

## Brand and tone
- **Palette:** an emerald frame (deep emerald page background) with **white cards** for forms, results and tables. That's about 90% emerald and white.
  - **Tangerine, about 10%, means only denial or risk:** the denied badge, risk bars, warnings. Never buttons or decoration.
  - Emerald also means approved.
  - Exact shades are chosen in phase 3.
- **Personality:** precise, calm, bank-grade, trustworthy, data-dense without clutter.
- **Must never feel like:** a student or Kaggle demo (default Streamlit look, emoji, rainbow charts), a flashy landing page (gradients, glows, marketing copy), or cluttered.
- **Reference:** an internal risk tool at a top bank.
- **Competitors:** other students' loan-approval projects.
- **Existing assets:** none to keep. The current palette (#003135, #024950, #0FA4AF, #AFDDE5, rust #964734) is being replaced.

## Platform and accessibility
- **Platform:** Streamlit with CSS and HTML blocks only; **no new packages**. Same deployment (`requirements.txt`, Streamlit Cloud).
- **Desktop only:** design for 1280–1600 px wide. Phones just must not break.
- **WCAG AA:**
  - All text at 4.5:1 contrast.
  - Tangerine goes on fills, bars and badges, not on small text set on emerald.
  - Visible focus rings.

## Must-haves vs won't-haves
- **Must:**
  - The 5 pages above, with all current features: one-applicant scoring with reasons and flips, CSV upload with downloads, method + SHAP + fairness + limits, 3-model comparison with the note.
  - A one-click or zero-click sample.
  - The GitHub link.
  - The emerald/white/tangerine rules.
- **Won't (this version):** new model features or retraining, a mobile-first layout, new Python packages or custom components, accounts or storage, any new features not listed here.
