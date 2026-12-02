# Mortgage Approval Check (UI redesign) — Requirements

## Summary
A redesign of the existing Streamlit app that scores US mortgage applications with a LightGBM model trained on 6.16M HMDA 2025 applications. The app is a portfolio piece for data science and finance roles. The redesign targets recruiters: within about 30 seconds they should understand what the project is and how good the model is, then see it decide a real-looking application. The palette is an emerald frame with white cards (about 90% of the design) and tangerine (about 10%), used only to mean denial or risk.

## Problem framing
### Problem statement
A recruiter skimming portfolios needs a way to understand what this mortgage model is and how good it is in about 30 seconds, then see it work, because a generic-looking demo gets closed before the depth (6M real applications, SHAP reasons, fairness audit, challenger models) is noticed.

### Primary user snapshot
A hiring manager or recruiter for a data science or finance role.
- **Context:** on a laptop between other tasks, with 10–20 portfolio links to review.
- **Jobs:** decide quickly whether the candidate is strong, spot real-world rigor, and find something concrete to ask in an interview.
- **Frustrations:** student demos that all look alike, numbers with no context, and tools that need instructions before they do anything.

### Key scenarios
1. **First look:** they click the link from the resume. Within one screen they read what the model does, on what data, and how well it scores, and they decide to keep going.
2. **Try it:** they click one button to score a sample applicant and see the decision, the denial probability, the reasons, and what would change the decision.
3. **Judge rigor:** they open the model comparison and see three models, the random baseline, and why a score of about 0.7 is good with public data.
4. **Probe:** before an interview, they check how the model decides and the fairness results.
5. **Stress-test:** a technical reviewer uploads a CSV to see batch scoring.

### How might we
- …make the project's depth obvious before anyone touches an input?
- …let a first-time visitor see a real decision with zero setup?
- …make modest metrics read as strong, honest results rather than weak scores?
- …keep it data-rich but calm, so it looks like a bank's internal tool rather than a class project?

## Problem
The current app looks generic and asks for input before it tells the project's story, so its depth (the data scale, explainability, fairness audit and model comparison) is easy to miss.

## Goals and success metrics
- A recruiter understands the project (data, model, quality) in about 30 seconds without help.
- A sample applicant can be scored with one click.
- The metrics come across as honest and strong, with the baseline and data limits in plain view.
- Nothing about it reads as a default Streamlit or Kaggle demo.

## Users
### Primary user
Recruiters and hiring managers for data science and finance roles.
### Secondary users
Technical interviewers checking rigor (model comparison, fairness, batch scoring).
### Roles and permissions
None. The app is public with no accounts.
### Context of use
Desktop or laptop, a quick first visit, possibly a second, longer visit before an interview.

## Core jobs (ranked)
1. Read what the project is: the data, the model and the headline quality.
2. Score a sample applicant in one click, then edit the inputs.
3. Compare the three models (with the baseline and the "why ~0.7 is good" note).
4. Understand how the model decides: inputs, SHAP drivers, fairness and limits.
5. Upload a CSV for batch scoring.

## Scope
### Must have
- A story-first opening: what it is, the data, the model and the key metrics.
- One-applicant scoring: the form, the decision, the denial probability, the reasons and "what would change it", plus a one-click sample.
- CSV upload with downloadable results.
- How the model decides: the inputs, the SHAP drivers, the fairness table and the limits.
- Model comparison: 3 models, 2–3 metrics, the baseline and the explanatory note.
- An emerald frame with white cards, and tangerine only for denial or risk.
- A "View code on GitHub" link in the top bar (added in phase 2).
### Should have
- Clear signposting so the visitor always knows where they are.
### Won't have (this version)
- New model features or retraining.
- A mobile-first layout (desktop only).
- New Python packages or custom components.

## Content and data
Everything shown already exists:
- The model outputs from `src/predict.py`.
- `reports/tables/test_metrics.csv`, `shap_importance.csv` and the `fairness_*.csv` files.
- The sample applications in `data/sample/`.

Nothing a user enters is stored.

## Platform and integrations
Streamlit (app.py), deployed on Streamlit Community Cloud from GitHub. Desktop only; phones need to not break, nothing more.

## Constraints
- Streamlit with CSS and HTML blocks only. No new packages, so it deploys exactly as now.
- WCAG AA contrast for all text (4.5:1). Tangerine goes on fills, bars and badges, not on small text set on emerald.

## Brand and tone
- **Personality:** precise, calm, bank-grade, trustworthy, data-dense without clutter.
- **Must never feel like:** a student or Kaggle demo, a flashy landing page (gradients, glows, marketing copy), cluttered.
- **References (liked / disliked):** liked: an internal risk tool at a top bank. Disliked: the default Streamlit look and startup landing pages.
- **Competitors:** other students' loan-approval portfolio projects.

## Lifecycle
None. There are no accounts, nothing is stored, and every visit starts fresh.

## Edge cases and states
Keep today's behavior, restyled to match:
- Blank fields are filled with typical values.
- Bad CSV rows get clear error messages.
- Very large CSVs skip cell coloring.
- An empty state is shown before anything is scored.

## Assumptions (signed off)
1. The problem today is that the app looks generic and doesn't tell the project's story before asking for input.
2. Success means a recruiter understands the project in about 30 seconds and scores a sample in one click.
3. The order is story → sample applicant → model comparison → how it decides → CSV upload.
4. There is no lifecycle: no accounts, no storage.
5. Today's edge-case behavior stays as it is.
6. The exact emerald and tangerine shades are picked in phase 3 and checked for AA contrast.
7. The reference is an internal risk tool at a top bank.

## Open questions
None.

## Decision log
| Decision | Options considered | Chosen | Why |
|---|---|---|---|
| Primary audience | Recruiters, loan officers, applicants | Recruiters | It's a portfolio project |
| Change size | Restyle only, restyle + layout, full redo | Restyle + layout rework | A fresh structure with the same features |
| Tangerine meaning | Denials/risk, buttons, both | Denials and risk | One consistent meaning: attention |
| Base | White, emerald, mixed | Emerald | The user's choice |
| Emerald depth | Emerald frame + white cards, deep everywhere, light tint | Emerald frame + white cards | Bold, but not dark mode (an earlier "not dark" wish) |
| First job | Try a sample, headline results, read what it is | Read what it is | The story before the tool |
| Tone | Bank-grade, fintech, editorial | Precise, calm, bank-grade | Suits finance recruiters |
| Tech limits | Streamlit + CSS, new packages | Streamlit + CSS only | Same deployment as now |
| Parts kept | — | All 4 | All show depth |
| Mobile | Readable, desktop only, mobile-first | Desktop only | The user's choice |
| Contrast | WCAG AA, look first | WCAG AA | Readability |
| GitHub link (phase 2) | Add, don't add | Add in the top bar | Demo to code in one click |
