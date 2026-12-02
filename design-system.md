# Design system — Mortgage Approval Check

Locked from the approved Overview (B3 · Craft) in phase 3. The tokens live in `assets/style.css` (CSS variables) and `.streamlit/config.toml` (Streamlit widget theme).

## Color tokens
| Token | Hex | Role |
|---|---|---|
| `--frame` | #0A4A38 | Page background (the emerald frame) |
| `--frame-2` | #0D5541 | Nav pill track, secondary surfaces on the frame |
| `--frame-line` | #1E6450 | Dividers on the frame |
| `--frame-line-2` | #2B735D | Metric separators on the frame |
| `--on-frame` | #FFFFFF | Headlines and numbers on the frame |
| `--on-frame-2` | #D3F0E2 | Body text on the frame |
| `--mint` | #9BE7C4 | Eyebrows and baseline notes on the frame (7.1:1) |
| `--card` | #FFFFFF | Cards: forms, results, tables |
| `--ink` | #0B2A21 | Text on cards |
| `--ink-2` | #4A6B60 | Secondary text on cards (5.9:1) |
| `--line` / `--line-2` | #EAF0ED / #DDEAE3 | Hairlines / box borders on cards |
| `--soft` | #F3F8F5 | Notes and quiet boxes on cards |
| `--track` | #F1F5F3 | Empty bar tracks |
| `--emerald` | #0A6B50 | Primary buttons, approved badge, links (6.5:1 on white) |
| `--approve-zone` / `--approve-ink` | #DDF2E7 / #0A4A38 | Approve side of the cutoff strip |
| **`--tangerine`** | **#E8740C** | **Risk only:** the denied badge, the needle, bars pushing toward denial, warning icons (3.0:1 as a graphic) |
| `--on-tangerine` | #1F0D00 | Text on tangerine fills (6.3:1) |
| `--deny-zone` / `--deny-ink` | #FDE6D2 / #5A2A00 | Deny side of the cutoff strip |
| `--tangerine-ink` | #9A4A06 | "Denied" as text on white (6.2:1) |

**Rule of 90/10:** emerald and white everywhere. Tangerine appears only where something means denial, risk or a warning, and never on buttons or decoration. Tangerine is never used for small text; use `--tangerine-ink` instead.

## Type
- **Inter Tight:** headings and UI. **JetBrains Mono:** numbers that are compared (metrics, probabilities, SHAP values). Use tabular numbers everywhere.
- **Scale (px):**
  - 52: page headline, weight 600, −0.035em tracking, `text-wrap: balance`
  - 36: metric numbers, mono
  - 20: card titles, weight 600
  - 18: lead text
  - 15: body
  - 14: UI
  - 13: labels and section headers, weight 600, `--ink-2`
  - 12: captions

## Spacing, radii and elevation
- **Spacing:** an 8 px rhythm of 4 · 8 · 12 · 16 · 24 · 32 · 40 · 48 · 56.
- **Radii:**
  - 7: nav item
  - 10: chips, inner boxes, nav track
  - 12: buttons
  - 16: link grid
  - 20: cards
  - 999: badges
- **Elevation:** one shadow, cards only: `0 20px 40px rgba(2,30,22,.28)`.

## Icons
Inline stroke SVGs: 2 px stroke, round caps, 14–18 px, `currentColor`. No emoji.

## Components
- **Top nav:** wordmark + a pill track (`--frame-2`) of page links. The current page is a white pill with ink text; the others use `--on-frame-2`. "View code on GitHub ↗" sits on the right. Built with `st.page_link` (Streamlit's own nav is hidden).
- **Page header (on the frame):**
  - an eyebrow line in mint with `/` separators
  - a 52 px headline
  - a lead paragraph
  - optional metrics in a 3-up `dl` with frame-line separators
- **Card:** white, radius 20, padding 32/40, one shadow. Its header row has a title (20/600) and a subtitle (14, `--ink-2`), with a hairline under it.
- **Decision badge:** pill, 15/600, with an icon. Denied = tangerine fill, `--on-tangerine` text, × icon. Approved = emerald fill, white text, ✓ icon.
- **Cutoff strip:**
  - a 40 px track split into the approve zone and the deny zone at the cutoff
  - a 2 px ink line at the cutoff and a 10% tick scale
  - a 4 px needle in the decision color, with the value tag above it
  - labels underneath: 0% · Approve · cutoff · Deny · 100%
  - decorative (`aria-hidden`); the probability is always repeated as text
- **Reason bars:** label + bold value, a mono SHAP value on the right, and a 6 px bar on `--track`. Tangerine pushes toward denial; emerald pushes toward approval.
- **Flip option:** a box with a `--line-2` border, radius 10. It shows the change on the left and its new probability (mono, emerald or tangerine-ink) on the right.
- **Buttons:**
  - Primary: emerald fill, white text, radius 12, 15–16/600, label left and arrow right.
  - Secondary: white with a `--line-2` border and emerald text.
  - Focus: a 2 px outline, offset 3 (mint on the frame, emerald on cards).
- **Note:** a `--soft` box, radius 10, with an info icon in emerald and 14 px text.
- **Link grid (on the frame):** 4 cells separated by 1 px `--frame-line` gaps, radius 16. Each cell has a mono number, title + →, and a description.
- **States:**
  - Loading: a skeleton of `--track` blocks plus a one-line message.
  - Error: a tangerine circle with !, a title, a plain explanation, "Try again" (primary) and a secondary link.

## Usage rules
1. Story before controls: each page opens with a header on the frame, then cards.
2. Every number comes with context (a baseline, a unit or its meaning).
3. One primary button per page.
4. Limits sit next to results, not in the footer.
5. The footer on every page reads "Research model on public HMDA 2025 data. Not a lending decision."
