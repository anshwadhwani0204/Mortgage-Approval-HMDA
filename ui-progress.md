# UI progress — Mortgage Approval Check redesign

- Canvas: https://claude.ai/artifact/EhJbwzkjYqjSbv2thbXN7t
- Design system: `design-system.md` plus tokens in `assets/style.css` and `.streamlit/config.toml` (locked in code, round 4)
- Current round: **Done.** The user chose "lock the system, build the app" instead of canvas round 5. All 5 pages are built in `app.py` in B3's style and checked in the local preview at 1440 px.

## Round 5 · Built directly in Streamlit (no canvas variations, by the user's choice)
- **Overview:** as approved, with B3 and fixes 1–6.
- **Workbench:** two cards, inputs (Loan / Borrower / Property) and a sticky decision card (strip, reasons, flips with probabilities, the lender's real decision while a sample is unchanged). It has "Load another sample" and "Reset to APP-0244", and re-scores as you type, so there's no Score button.
- **Model comparison:** one row per metric with bars, the random-guess tick, a legend, and the table in an expander; plus a "why about 0.7 is good" card.
- **How it decides:** inputs used / never used / the decision; the top 10 SHAP drivers; fairness with a finding note, the table and limits.
- **Batch scoring:** an upload card (template, 500 test applications), error blocks, and a results card (summary stats, accuracy against real outcomes, coloured table, download).

## Round 3 · Fixes applied to B3 (user approved the high and medium fixes)
1. The CTA moved to a full-width row at the bottom of the panel, with helper text.
2. "68.8% chance of denial" is visible text in the panel header (the strip is decorative only).
3. The lender's real decision is shown: approved, so this is a false denial; the model is right on 88% of test applications.
4. The limits line (no credit scores) now sits under the metrics instead of in the footer.
5. Loading and error states for the decision panel are on their own artboard, "B3 · Decision panel states".
6. Build note: hide Streamlit's own nav (`st.navigation(position="hidden")`) and draw this nav with `st.page_link`, styled by CSS.
- Skipped: 7 (bigger 12 px captions).

## Round 1 · Directions
- **A · Ledger:** one white sheet on an emerald frame. IBM Plex Sans + Mono, square corners, hairline rules. Signature: a baseline ruler under each metric (model bar vs the random tick).
- **B · Risk desk:** headline and metrics in white on emerald, with a wide white decision panel below. Inter Tight + JetBrains Mono, rounded 16 px. Signature: a full-width approve/deny cutoff strip with the sample's marker.
- **C · Dossier:** a white document with a mint "model record" spine (model, status, data, split, cutoff, fairness) and numbered sections (§1–§4). Space Grotesk + Inter.

Sample used: APP-0244.
- Denied, 68.8% denial probability against the 66.3% cutoff.
- Top reasons: loan-to-income 5.4×, DTI 55%, income $42k.
- Approved instead with DTI 49% or a loan of $214,000.

## Round 2 · Variations of B
- **B1 · Hierarchy:** two columns. Story and metrics on emerald on the left; a large white decision card on the right with a 64 px probability and a full-width CTA. Other pages reduced to text links.
- **B2 · Signature:** interactive "What if" chips (As applied / DTI 49% / Loan $214,000) move the marker across the cutoff, and the badge flips to Approved (48.2% / 51.3%). The metrics get baseline rulers, borrowed from A.
- **B3 · Craft:** 8 px rhythm, tabular numbers, a needle marker with a value tag, a tick scale, a cutoff gap stated as "2.5 points over", flip options with their probabilities, and a seamless 4-up link grid.

## Picks
- Round 1: **B · Risk desk**. The cutoff strip makes "the model works, and here's how close the call was" obvious in one look.
- Round 2: **B3 · Craft** (the user's pick, on its own; the B2 chips were not combined in). The most refined, bank-grade version.
