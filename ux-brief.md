# Mortgage Approval Check (UI redesign) — UX brief

Source: `requirements.md`. Chosen concept: **Hybrid C + B, a "model dossier" with a workbench.**

## Problem and user (from requirements)
A recruiter skimming portfolios needs to understand what this mortgage model is and how good it is in about 30 seconds, then see it work. The primary user is a recruiter or hiring manager on a laptop, reviewing many links quickly and looking for rigor.

## Concepts explored

### A · Case study scroll (rejected)
One long page read top to bottom, with the live tool built in partway down.
- **Mental model:** a project write-up you can poke at.
- **Optimizes for:** the story in order, with no navigation.
- **Sacrifices:** jumping back to one section; CSV upload is buried.
- **Why it lost:** Streamlit reruns can jump the scroll position mid-page, everything on one page risks clutter, and a second visit means hunting by scrolling.

### B · Risk analyst workbench (rejected as a whole; its scoring page kept)
A tool-first console: inputs on the left, the decision on the right, a stats strip on top, everything else in tabs.
- **Mental model:** an underwriter's internal tool.
- **Optimizes for:** the "real bank tool" impression and a zero-click decision.
- **Sacrifices:** the story-first opening chosen in phase 1.
- **Why it lost:** recruiters would see a tool before knowing what it is. Its two-panel layout lives on as the Workbench page.

### C · Model dossier (chosen, merged with B)
A multi-page app organized like a model registry entry.
- **Mental model:** the documentation page for a production model, with a live demo.
- **Optimizes for:** signposting, story first, and every section one click away.
- **Risk:** visitors who never leave Overview miss the tool. Fixed by the hybrid: Overview shows an already-scored sample card.

### Comparison
| Criterion | A | B | C |
|---|---|---|---|
| Time to value (~30 s) | ✅ | ⚠️ tool before story | ✅ |
| Effort to score a sample | scroll, 0 clicks | 0 clicks | 1 click |
| Must-have coverage | ✅ | ✅ (weak story) | ✅ |
| Fit: recruiter, desktop | ✅ | ⚠️ technical users | ✅ |
| Signposting | ⚠️ | ✅ | ✅ strongest |
| Build complexity | low, scroll jumps | low | medium (`st.navigation`, built in) |
| Second visit | ⚠️ | ✅ | ✅ |
| Calm, uncluttered | ⚠️ | ✅ | ✅ |
| Stands out | medium | high | high |

## User journey map
| Stage | User goal | Actions | Thoughts and feelings | Pain points | Opportunities |
|---|---|---|---|---|---|
| Discover | Decide whether to click | Clicks the link on the resume or GitHub | "Another loan demo?" | Low expectations | The page title and preview say "6.2M real mortgage applications" |
| First look (Overview) | Understand it in ~30 s | Reads the headline, metrics and sample card | "Real data, and it explains itself" | Jargon, numbers with no context | Metrics next to their baselines; a sample decision already visible |
| Try (Workbench) | See it decide | Opens the sample, changes inputs, re-scores | "It shows why, and what would flip it" | Too many inputs, HMDA codes | Grouped inputs, plain labels, sample preloaded |
| Judge (Comparison) | Check rigor | Compares 3 models with the baseline | "Honest; they know the limits" | Modest-looking 0.7 scores | The "why ~0.7 is good" note next to the numbers |
| Probe (How it decides) | Prepare interview questions | Reads drivers, fairness and limits | "Fair-lending awareness" | Dense tables | A finding headline above each table |
| Stress-test (Batch) | Try it at scale | Template → upload → download results | "Production-minded" | File-format errors | Template plus a 500-row file; exact error lists |

## User flows

**Job 1 · Understand the project**
1. Land on Overview.
2. Read the headline (what it does).
3. Read the 3 metrics, each next to its baseline.
4. See the sample decision card.
- *Alternative:* the top navigation goes to any page.
- *Failure:* a cold start loads the model slowly → the story text renders first, and the card shows a skeleton with "Loading model…".

**Job 2 · Score an applicant**
1. Overview → "Open in the workbench".
2. The sample is preloaded and already scored.
3. Edit inputs.
4. Click "Score application".
5. See the decision, the denial probability against the cutoff, the top reasons, and what would change it.
- *Alternatives:* "Load another sample" (a random test row); "Reset" to the defaults; blank fields use typical values, with a visible note; "All inputs and their effect" opens the full SHAP table.
- *Failure:* an impossible or out-of-range value → an inline field message, and the last result stays on screen.

**Job 3 · Compare models**
1. Model comparison: finding headline.
2. Table: LR, RF, LightGBM and random guess × ROC-AUC, PR-AUC, F1.
3. Chart.
4. Metric meanings.
5. The "why ~0.7 is good" note.
6. "See how LightGBM decides →".

**Job 4 · Understand how it decides**
1. Inputs used and never used.
2. Top 10 drivers (SHAP).
3. Fairness table, with a one-line finding.
4. Limits.
5. "Try it in the workbench →".

**Job 5 · Batch scoring**
1. Download the template or the 500 test applications.
2. Upload a CSV.
3. Validate.
4. Score.
5. Summary: approval rate, plus accuracy if an `approved` column exists.
6. Results table.
7. Download results.
- *Failures:* an unreadable file → "That file couldn't be read as CSV" with the error; missing or invalid columns → a list of the problems, nothing scored; a very large file → scored, but table colouring is skipped, with a note.

## Information architecture
- **Global:** top navigation with 5 pages in journey order: Overview · Workbench · Model comparison · How it decides · Batch scoring.
  - "View code on GitHub" link on the right.
  - Footer on every page: "Research model on public HMDA 2025 data. Not a lending decision."
- **Contextual:** each page ends with one link to the next logical page.
- **Built with:** `st.navigation` and `st.Page`, both built into Streamlit.

## Screen inventory

### 1. Overview — key screen, hero
- **Purpose:** understand the project in 30 s (job 1).
- **Primary action:** Open in the workbench. **Secondary:** top navigation, GitHub.
- **Content, in priority order:**
  1. Headline: what it does.
  2. Scale: 6,161,860 applications, HMDA 2025.
  3. 3 metrics next to their baselines: ROC-AUC 0.872 (random 0.5), PR-AUC 0.727 (random 0.18), F1 0.644.
  4. Sample decision card: decision, denial probability, top 3 reasons.
  5. "What's inside": 4 cards linking to Workbench, Comparison, How it decides and Batch.
  6. Limits line.
- **States:** loading (skeleton card); error (model missing → a message, story still shown). First-time and returning visits are the same.
- **Obvious at a glance:** what it is, how good it is, and that it really works.

### 2. Workbench — key screen
- **Purpose:** score one applicant and see why (job 2).
- **Primary action:** Score application. **Secondary:** Load another sample, Reset, "All inputs and their effect".
- **Content:**
  - **Left, inputs grouped as:** Loan (amount, purpose, type, lien, term), Borrower (income, DTI, age, co-applicant, income not reported, state), Property (value, auto loan-to-value toggle or LTV, occupancy, construction).
  - **Right, in priority order:**
    1. Decision badge.
    2. Denial probability bar with the cutoff marker.
    3. Top reasons.
    4. What would change it.
    5. Full effects (collapsed).
- **States:** first visit has the sample preloaded and scored; field errors show inline; a note appears when blanks are filled with defaults.
- **Obvious at a glance:** approve or deny, how close to the cutoff, and why.

### 3. Model comparison — supporting screen
- **Purpose:** judge rigor (job 3).
- **Primary action:** See how LightGBM decides →.
- **Content:**
  1. Finding headline.
  2. Table with the random baseline.
  3. Chart.
  4. Metric meanings.
  5. "Why ~0.7 is good".
- **States:** static.
- **Obvious at a glance:** LightGBM wins, and every model far beats random.

### 4. How it decides — supporting screen
- **Purpose:** probe the method and fairness (job 4).
- **Primary action:** Try it in the workbench →.
- **Content:**
  1. Inputs used and never used.
  2. Top 10 drivers.
  3. Fairness table plus a finding headline.
  4. Limits.
- **States:** static.
- **Obvious at a glance:** no protected attributes are used, and every group passes the 4/5ths rule.

### 5. Batch scoring — key screen for technical reviewers
- **Purpose:** score a CSV (job 5).
- **Primary action:** Upload CSV. **Secondary:** Template, 500 test applications, Download results.
- **Content:**
  1. Upload box.
  2. Format help.
  3. After scoring: summary numbers, accuracy check, results table.
- **States:**
  - Empty: instructions and downloads.
  - Loading: progress with the row count.
  - Error: a list of problems.
  - Success: summary, table and download.
- **Obvious at a glance:** exactly what format it needs, and the results.

**Content note:** the Overview sample is an applicant who is **denied, but close to the cutoff**, so the first decision shows tangerine, real reasons and a meaningful "what would change it".

## Hero screen
**Overview.** The first 30 seconds decide whether a recruiter keeps going, and Overview is where they're spent. It also holds the sample decision card, so designing it first sets both the story language and the decision component the Workbench reuses.

## UX principles
1. **Story before controls.** Explain first, then invite interaction.
2. **No number without context.** Every metric sits next to its baseline, unit or meaning.
3. **Tangerine means risk, nothing else.**
4. **One topic and one primary action per page.**
5. **Honest by default.** Limits appear next to results.

**Voice and tone:** plain English, short sentences, specific numbers, no hype, and "the model" not "AI". Calm and exact, like a careful analyst.

## Traceability
- Every must-have in `requirements.md` maps to a screen.
- The GitHub link was added to the requirements in this phase, with the user's approval.
- Nothing designed is out of scope.
