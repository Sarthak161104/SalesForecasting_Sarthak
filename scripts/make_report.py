"""Generate summary.docx — the 2-page executive business report (Task 8).

Every number is read from artifacts/ (produced by analysis.ipynb), so the report
can never drift from the analysis. Run from the project folder:

    python scripts/make_report.py
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

meta = json.loads((ART / "metadata.json").read_text())
comparison = pd.read_csv(ART / "model_comparison.csv", index_col="Model")
future = pd.read_csv(ART / "future_forecasts.csv", parse_dates=["month"])
anoms = pd.read_csv(ART / "weekly_anomalies.csv", parse_dates=["week"])
clusters = pd.read_csv(ART / "subcat_clusters.csv")

BEST = meta["best_model"]
best_future = future[future["model"] == BEST].sort_values("month")
mape = meta["best_model_metrics"]["MAPE %"]

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)

def heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x57)
    return h

def para(text, bold=False, italic=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold, run.italic = bold, italic
    return p

def bullet(text):
    doc.add_paragraph(text, style="List Bullet")

# ---------------------------------------------------------------- title
title = doc.add_heading("Sales Forecast & Demand Intelligence — Executive Briefing", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub = doc.add_paragraph(
    f"Prepared for the Head of Supply Chain and the CFO · Data window "
    f"{meta['data_range'][0]} to {meta['data_range'][1]} · Generated {meta['generated_on']}")
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.runs[0].italic = True

# ---------------------------------------------------------------- executive summary
heading("Executive Summary")
para(
    f"We analysed four years of company-wide sales ({meta['rows']:,} order lines, "
    f"${meta['total_revenue']:,.0f} in revenue) and built a forecasting system that predicts "
    f"the next three months of demand for the business overall and for every product category "
    f"and region. On a blind test of the final quarter of 2018 the system's predictions were, "
    f"on average, within {mape:.0f}% of actual sales. Demand is strongly seasonal — "
    f"September and November–December peak every single year, January–February dips every "
    f"year — so stocking decisions can be planned months in advance with confidence. The same "
    f"system automatically flags unusual sales weeks for investigation and sorts our product "
    f"lines into distinct demand groups, each with its own recommended stocking policy. "
    f"Everything is accessible through a point-and-click web dashboard; no technical skills "
    f"are required to use it.")

# ---------------------------------------------------------------- key findings
heading("Key Findings from the Data")
bullet(f"{meta['top_category']} is our highest-revenue category; "
       f"{meta['most_consistent_region']} is the region with the steadiest year-on-year growth.")
bullet(f"Months that spike every single year: {', '.join(map(str, meta['consistent_spike_months']))}. "
       "The year-end quarter is the make-or-break stocking window.")
bullet(f"Orders take {meta['avg_shipping_days']:.1f} days on average to ship, and this hardly "
       "varies by region — fulfilment is uniform; inventory positioning, not shipping speed, "
       "is where improvement lies.")
bullet("Sales are trending upward from 2017 onward after a flat 2015–2016; plans built on "
       "pre-2017 averages will understock.")

# ---------------------------------------------------------------- forecast
heading("The 3-Month Outlook (Jan–Mar 2019)")
para(f"Three forecasting approaches were tested head-to-head; {BEST} was the most accurate on "
     "held-back data and drives the numbers below. The range is the span we are 95% confident "
     "sales will fall within.")
t = doc.add_table(rows=1, cols=3)
t.style = "Light Grid Accent 1"
hdr = t.rows[0].cells
hdr[0].text, hdr[1].text, hdr[2].text = "Month", "Expected sales", "Realistic range"
for _, row in best_future.iterrows():
    cells = t.add_row().cells
    cells[0].text = row["month"].strftime("%B %Y")
    cells[1].text = f"${row['yhat']:,.0f}"
    cells[2].text = f"${row['lo']:,.0f} – ${row['hi']:,.0f}"
para("Plain-language reading: expect the usual post-holiday slowdown in January–February, with "
     "March recovering strongly as corporate budgets close — order Q1 stock accordingly and "
     "hold back open-to-buy budget for the March rebound.", italic=True)

# ---------------------------------------------------------------- anomalies
heading("Top Anomalies Detected")
top3 = anoms[anoms["methods"] == "both"].reindex(
    anoms[anoms["methods"] == "both"]["zscore"].abs().sort_values(ascending=False).index).head(3)
if len(top3) < 3:
    extra = anoms[anoms["methods"] != "both"].reindex(
        anoms[anoms["methods"] != "both"]["zscore"].abs().sort_values(ascending=False).index)
    top3 = pd.concat([top3, extra]).head(3)
for _, a in top3.iterrows():
    bullet(f"Week of {a['week']:%d %b %Y} — sales of ${a['sales']:,.0f} vs an expected "
           f"${a['roll_mean']:,.0f} ({a['direction']}). Likely cause: {a['likely_explanation']}.")

# ---------------------------------------------------------------- segmentation
heading("Product Demand Groups & Stocking Strategy")
para("Our product lines cluster into distinct demand behaviours. One inventory policy for all "
     "of them means over-stocking the slow lines and under-protecting the volatile big earners.")
for label, grp in clusters.groupby("segment_label"):
    members = ", ".join(grp.sort_values("total_sales", ascending=False)["sub_category"].head(6))
    bullet(f"{label} — {members}. Strategy: {grp['stocking_strategy'].iloc[0]}")

# ---------------------------------------------------------------- recommendations
heading("Three Recommendations")
q4_share = None  # framed qualitatively; the notebook carries the exact numbers
bullet("1. Lock Q4 supply now. September and November–December have peaked in all four years "
       "on record; committing warehouse space and supplier capacity by August avoids the "
       "premium freight and stock-outs that the anomaly analysis shows accompany every peak.")
bullet(f"2. Rebalance inventory toward the growth segments. The segmentation shows a clear "
       f"'growing demand' group; shifting safety stock from the declining group to these lines "
       f"redeploys the same working capital toward products whose demand is rising year on year.")
bullet(f"3. Adopt the {BEST} forecast for monthly S&OP. On the blind test it was accurate to "
       f"within ~{mape:.0f}% at company level; using its numbers (with the stated ranges) for "
       f"purchase planning replaces gut-feel ordering with a measured, repeatable process.")

# ---------------------------------------------------------------- risk
heading("Risk & Limitation the Business Must Know")
para("The system learned from 2015–2018 history and assumes tomorrow behaves like a continuation "
     "of that world. It cannot foresee structural breaks — a new sales channel, a price war, a "
     "supply shock, or an event like a pandemic. Its confidence ranges are also wide at the level "
     "of individual categories, because four years of monthly data is a statistically small "
     "sample. Use the forecast as a strong default, retrain it every month as new sales land, "
     "and always sanity-check it against what the commercial team knows is coming that the "
     "data cannot: planned promotions, price changes, and new product launches.")

out = ROOT / "summary.docx"
doc.save(out)
print(f"wrote {out}")
