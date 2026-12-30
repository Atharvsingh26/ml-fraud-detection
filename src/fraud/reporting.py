"""CSV and printable HTML incident report exporters."""

from __future__ import annotations

import datetime as dt
import html

import pandas as pd

from .engine import ModelMetrics


def to_csv_bytes(scored_df: pd.DataFrame) -> bytes:
    """Export scored transactions as UTF-8 CSV bytes with BOM for spreadsheet compatibility."""
    return scored_df.to_csv(index=False).encode("utf-8-sig")


def to_html_alert_report(
    scored_df: pd.DataFrame,
    metrics: dict[str, ModelMetrics],
    model_name: str,
    threshold: float,
) -> str:
    """Generate a self-contained printable HTML fraud alert summary."""
    flagged = scored_df[scored_df["predicted_fraud"] == 1]
    total_tx = len(scored_df)
    flagged_cnt = len(flagged)
    protected_amt = (
        float(flagged["amount_usd"].sum())
        if "amount_usd" in flagged.columns and flagged_cnt
        else 0.0
    )
    active_m = metrics[model_name]
    generated_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    model_rows = "".join(
        f"<tr><td><strong>{html.escape(m.model_name)}</strong></td><td>{m.model_type}</td>"
        f"<td>{m.pr_auc:.4f}</td><td>{m.roc_auc:.4f}</td><td>{m.f1:.4f}</td>"
        f"<td>{m.precision:.4f}</td><td>{m.recall:.4f}</td><td>{m.specificity:.4f}</td></tr>"
        for m in metrics.values()
    )

    alert_rows = ""
    for _, row in flagged.head(25).iterrows():
        tid = html.escape(str(row.get("transaction_id", "-")))
        amt = float(row.get("amount_usd", 0.0))
        cat = html.escape(str(row.get("merchant_category", "-")))
        chan = html.escape(str(row.get("channel", "-")))
        score = float(row.get("risk_score", 0.0))
        tier = html.escape(str(row.get("risk_tier", "-")))
        reason = html.escape(str(row.get("top_risk_reason", "-")))
        alert_rows += (
            f"<tr><td><strong>{tid}</strong></td><td>${amt:,.2f}</td><td>{cat}</td>"
            f"<td>{chan}</td><td><strong>{score:.1f}%</strong></td><td>{tier}</td><td>{reason}</td></tr>"
        )
    if not alert_rows:
        alert_rows = (
            '<tr><td colspan="7" style="text-align:center;color:#64748b;">'
            "No alerts flagged at the selected threshold.</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>ML-Based Fraud Detection System - Incident Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1e293b; background: #f1f5f9; margin: 28px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; background: #fff; padding: 32px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ margin: 0 0 6px 0; color: #0f172a; font-size: 22px; }}
  h2 {{ margin-top: 24px; color: #991b1b; border-bottom: 2px solid #e2e8f0; padding-bottom: 5px; font-size: 16px; }}
  .meta {{ color: #64748b; font-size: 12.5px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }}
  .kpi {{ background: #fef2f2; border: 1px solid #fecaca; border-radius: 8px; padding: 12px; text-align: center; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; color: #991b1b; }}
  .kpi .l {{ font-size: 11.5px; color: #475569; margin-top: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 7px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; color: #fff; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  @media print {{ body {{ margin: 0; background: #fff; }} .wrap {{ box-shadow: none; padding: 12px; }} }}
</style></head><body><div class="wrap">
<h1>ML-Based Fraud Detection System - Incident Summary</h1>
<div class="meta">Model: <strong>{html.escape(model_name)}</strong> | Threshold: <strong>{threshold * 100:.0f}%</strong> | Generated: {generated_at}</div>
<div class="kpis">
  <div class="kpi"><div class="v">{total_tx:,}</div><div class="l">Transactions Screened</div></div>
  <div class="kpi"><div class="v">{flagged_cnt:,}</div><div class="l">Flagged Alerts</div></div>
  <div class="kpi"><div class="v">${protected_amt:,.2f}</div><div class="l">Flagged Exposure</div></div>
  <div class="kpi"><div class="v">{active_m.pr_auc:.3f} / {active_m.roc_auc:.3f}</div><div class="l">PR-AUC / ROC-AUC</div></div>
</div>
<h2>Model Evaluation Summary</h2>
<table><thead><tr><th>Model</th><th>Type</th><th>PR-AUC</th><th>ROC-AUC</th><th>F1</th><th>Precision</th><th>Recall</th><th>Specificity</th></tr></thead><tbody>{model_rows}</tbody></table>
<h2>Top Flagged Alerts (Up to 25 Highest Risk)</h2>
<table><thead><tr><th>TX ID</th><th>Amount</th><th>Category</th><th>Channel</th><th>Risk</th><th>Tier</th><th>Primary Risk Factor</th></tr></thead><tbody>{alert_rows}</tbody></table>
</div></body></html>"""
