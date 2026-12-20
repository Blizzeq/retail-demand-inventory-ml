"""Self-contained offline HTML dashboard generator with zero external dependencies."""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def _safe_json_for_script(payload: Any) -> str:
    """Serialize JSON safely for embedding inside a `<script type="application/json">` tag."""
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _as_float(val: Any, default: float = 0.0) -> float:
    """Convert pandas scalar safely to float for mypy and runtime safety."""
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return default if pd.isna(out) else out


def _fmt_num(val: Any, decimals: int = 0) -> str:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if pd.isna(f):
        return "n/a"
    return f"{f:,.{decimals}f}"


def _build_bar_svg(rows: list[tuple[str, float, str]], width: int = 560) -> str:
    """Render a minimal inline horizontal bar SVG with escaped labels."""
    if not rows:
        return ""
    max_val = max(max(v for _, v, _ in rows), 1.0)
    bar_h = 24
    gap = 10
    label_w = 175
    pad_r = 90
    chart_w = width - label_w - pad_r
    height = len(rows) * (bar_h + gap) + 10
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Simulated total cost comparison" class="bar-svg">'
    ]
    for i, (label, val, color) in enumerate(rows):
        y = 6 + i * (bar_h + gap)
        bw = max(2.0, (val / max_val) * chart_w)
        parts.append(
            f'<text x="0" y="{y + 16}" class="svg-label">{html.escape(label)}</text>'
            f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="3" fill="{html.escape(color)}"/>'
            f'<text x="{label_w + bw + 8:.1f}" y="{y + 16}" class="svg-val">'
            f"{_fmt_num(val, 0)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def build_dashboard_html(reports_dir: Path, output_path: Path) -> Path:
    """Generate a single offline HTML dashboard from run artifacts in `reports_dir`."""
    sim_path = reports_dir / "simulation_summary.csv"
    fc_path = reports_dir / "forecast_metrics.csv"
    sku_path = reports_dir / "sku_breakdown.csv"
    abc_path = reports_dir / "abc_xyz_metrics.csv"
    sweep_path = reports_dir / "quantile_sweep.csv"
    plan_path = reports_dir / "reorder_plan.csv"
    meta_path = reports_dir / "run_summary.json"
    mon_path = reports_dir / "monitor_report.json"

    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    mon: dict[str, Any] = (
        json.loads(mon_path.read_text(encoding="utf-8")) if mon_path.exists() else {}
    )
    sim_df = pd.read_csv(sim_path) if sim_path.exists() else pd.DataFrame()
    fc_df = pd.read_csv(fc_path) if fc_path.exists() else pd.DataFrame()
    sku_df = pd.read_csv(sku_path) if sku_path.exists() else pd.DataFrame()
    abc_df = pd.read_csv(abc_path) if abc_path.exists() else pd.DataFrame()
    sweep_df = pd.read_csv(sweep_path) if sweep_path.exists() else pd.DataFrame()
    plan_df = pd.read_csv(plan_path) if plan_path.exists() else pd.DataFrame()

    # Summary KPI cards
    kpis: list[tuple[str, str, str]] = []
    if meta:
        kpis.append(
            (
                "Cohort SKUs",
                str(meta.get("cohort_size", "n/a")),
                str(meta.get("eval_first_origin", "")),
            )
        )
        wr = meta.get("lgb_sku_win_rate_vs_ma_normal")
        if wr is not None:
            kpis.append(("LGB SKU Win Rate", f"{float(wr) * 100:.1f}%", "vs MA(4)+Normal"))
    if not sim_df.empty:
        s_map = sim_df.set_index("model")
        if "lightgbm_quantile" in s_map.index and "moving_avg_normal" in s_map.index:
            lgb_c = _as_float(s_map.loc["lightgbm_quantile", "total_cost"])
            ma_c = _as_float(s_map.loc["moving_avg_normal", "total_cost"])
            delta = (lgb_c / ma_c - 1.0) * 100.0 if ma_c > 0 else 0.0
            kpis.append(
                ("Cost Delta (L=1)", f"{delta:+.1f}%", f"{_fmt_num(lgb_c)} vs {_fmt_num(ma_c)}")
            )
    if mon:
        kpis.append(
            (
                "Monitor Status",
                str(mon.get("overall_status", "n/a")),
                str(mon.get("data_source", "")),
            )
        )

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(val)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div></div>'
        for label, val, sub in kpis
    )

    color_map = {
        "oracle": "#111827",
        "lightgbm_quantile": "#1D4ED8",
        "sku_empirical_quantile": "#0F766E",
        "moving_avg_normal": "#64748B",
        "ridge_log_quantile": "#D97706",
    }
    bar_rows = (
        [
            (str(r["model"]), float(r["total_cost"]), color_map.get(str(r["model"]), "#475569"))
            for _, r in sim_df.sort_values("total_cost").iterrows()
        ]
        if not sim_df.empty
        else []
    )
    bar_svg = _build_bar_svg(bar_rows)

    # Model summary table rows
    model_rows_html = ""
    if not sim_df.empty:
        fc_map = fc_df.set_index("model") if not fc_df.empty else pd.DataFrame()
        for _, r in sim_df.sort_values("total_cost").iterrows():
            m = str(r["model"])
            wape_s = (
                f"{_as_float(fc_map.loc[m, 'wape_p50']) * 100:.2f}%" if m in fc_map.index else "n/a"
            )
            pb_s = (
                f"{_as_float(fc_map.loc[m, 'pinball_target']):.2f}" if m in fc_map.index else "n/a"
            )
            cov_s = (
                f"{_as_float(fc_map.loc[m, 'coverage_target']) * 100:.2f}%"
                if m in fc_map.index
                else "n/a"
            )
            model_rows_html += (
                f'<tr><th scope="row">{html.escape(m)}</th>'
                f"<td>{html.escape(wape_s)}</td>"
                f"<td>{html.escape(pb_s)}</td>"
                f"<td>{html.escape(cov_s)}</td>"
                f"<td>{float(r['fill_rate']) * 100:.2f}%</td>"
                f"<td>{_fmt_num(r['holding_cost'])}</td>"
                f"<td>{_fmt_num(r['stockout_cost'])}</td>"
                f"<td><strong>{_fmt_num(r['total_cost'])}</strong></td></tr>"
            )

    # ABC-XYZ table rows
    abc_rows_html = ""
    if not abc_df.empty:
        for _, r in abc_df.iterrows():
            c_delta = r.get("cost_delta_pct")
            c_delta_s = f"{_as_float(c_delta):+.1f}%" if pd.notna(c_delta) else "n/a"
            wr = r.get("lgb_sku_win_rate")
            wr_s = f"{_as_float(wr) * 100:.1f}%" if pd.notna(wr) else "n/a"
            abc_rows_html += (
                f'<tr><th scope="row">{html.escape(str(r["abc_xyz"]))}</th>'
                f"<td>{int(r['n_skus'])}</td>"
                f"<td>{float(r['lgb_pinball_target']):.2f}</td>"
                f"<td>{float(r['ma_pinball_target']):.2f}</td>"
                f"<td>{float(r['pinball_delta_pct']):+.1f}%</td>"
                f"<td>{html.escape(c_delta_s)}</td>"
                f"<td>{html.escape(wr_s)}</td></tr>"
            )

    # Quantile sweep summary (best empirical q vs textbook Newsvendor q*)
    sweep_rows_html = ""
    if not sweep_df.empty:
        lgb_sw = sweep_df.loc[sweep_df["model"] == "lightgbm_quantile"]
        for ratio, grp in lgb_sw.groupby("b_over_h", sort=True):
            best = grp.sort_values("total_cost").iloc[0]
            q_star = _as_float(ratio) / (_as_float(ratio) + 1.0)
            sweep_rows_html += (
                f'<tr><th scope="row">b/h = {_as_float(ratio):.0f}</th>'
                f"<td>{q_star:.2f}</td>"
                f"<td>{float(best['policy_quantile']):.2f}</td>"
                f"<td>{_fmt_num(best['total_cost'])}</td>"
                f"<td>{float(best['fill_rate']) * 100:.2f}%</td></tr>"
            )

    # Filterable SKU rows rendered statically so page works even without JS.
    sku_classes = (
        sorted(sku_df["abc_xyz"].astype(str).unique().tolist()) if not sku_df.empty else []
    )
    class_options = "".join(
        f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in sku_classes
    )
    sku_rows_html = ""
    if not sku_df.empty:
        for _, r in sku_df.sort_values("cost_delta").iterrows():
            code = str(r["stock_code"])
            seg = str(r["abc_xyz"])
            winner = str(r["winner"])
            lgb_cost = float(r["lgb_cost"])
            ma_cost = float(r["ma_cost"])
            delta = float(r["cost_delta"])
            lgb_fill = float(r["lgb_fill_rate"]) * 100.0
            train_vol = float(r["train_total_units"])
            badge_cls = "win-ml" if winner == "lightgbm_quantile" else "win-ma"
            short_win = "LightGBM" if winner == "lightgbm_quantile" else "MA(4)"
            sku_rows_html += (
                f'<tr data-sku="{html.escape(code.lower())}" '
                f'data-seg="{html.escape(seg)}" '
                f'data-winner="{html.escape(winner)}">'
                f'<th scope="row">{html.escape(code)}</th>'
                f'<td data-value="{html.escape(seg)}">{html.escape(seg)}</td>'
                f'<td data-value="{train_vol:.2f}">{_fmt_num(train_vol)}</td>'
                f'<td data-value="{lgb_cost:.2f}">{_fmt_num(lgb_cost)}</td>'
                f'<td data-value="{ma_cost:.2f}">{_fmt_num(ma_cost)}</td>'
                f'<td data-value="{delta:.2f}">{delta:+,.0f}</td>'
                f'<td data-value="{lgb_fill:.2f}">{lgb_fill:.1f}%</td>'
                f'<td data-value="{html.escape(short_win)}">'
                f'<span class="badge {badge_cls}">{html.escape(short_win)}</span></td>'
                f"</tr>"
            )

    # Optional reorder plan section (only if reports/reorder_plan.csv exists).
    plan_section_html = ""
    if not plan_df.empty:
        p_rows = "".join(
            f'<tr><th scope="row">{html.escape(str(r["sku"]))}</th>'
            f"<td>{html.escape(str(r['abc_xyz']))}</td>"
            f"<td>{html.escape(str(r['model_used']))}</td>"
            f"<td>{_fmt_num(r['on_hand'], 1)}</td>"
            f"<td>{_fmt_num(r['forecast_target_q'], 1)}</td>"
            f"<td><strong>{_fmt_num(r['recommended_order_qty'], 0)}</strong></td>"
            f"<td>{html.escape(str(r['note']))}</td></tr>"
            for _, r in plan_df.head(50).iterrows()
        )
        plan_section_html = f"""
        <section class="card">
          <h2 id="plan-caption">Sample Reorder Plan (top 50 rows)</h2>
          <div tabindex="0" role="region" aria-labelledby="plan-caption" class="table-wrapper">
            <table>
              <caption class="sr-only">Reorder plan output</caption>
              <thead>
                <tr>
                  <th scope="col">SKU</th>
                  <th scope="col">ABC-XYZ</th>
                  <th scope="col">Model</th>
                  <th scope="col">On Hand</th>
                  <th scope="col">Forecast q*</th>
                  <th scope="col">Order Qty</th>
                  <th scope="col">Note</th>
                </tr>
              </thead>
              <tbody>{p_rows}</tbody>
            </table>
          </div>
        </section>"""

    page_title = "Retail Demand and Inventory Report"
    subtitle = (
        f"Source: {meta.get('data_source', 'local run')} | "
        f"Eval: {meta.get('eval_first_origin', 'n/a')} to {meta.get('eval_last_origin', 'n/a')} | "
        f"Protection window: {meta.get('protection_window_weeks', 'n/a')} weeks"
    )
    meta_json = _safe_json_for_script({"sku_count": int(len(sku_df))})

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(page_title)}</title>
  <style>
    :root {{
      --bg: #F8FAFC;
      --surface: #FFFFFF;
      --ink: #0F172A;
      --muted: #475569;
      --border: #CBD5E1;
      --accent: #1D4ED8;
      --ok-bg: #DBEAFE;
      --ok-ink: #1E40AF;
      --ma-bg: #E2E8F0;
      --ma-ink: #334155;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.45;
    }}
    main {{
      max-inline-size: 1180px;
      margin: 0 auto;
      padding: 1.5rem 1.25rem 3rem;
    }}
    header {{ margin-block-end: 1.25rem; }}
    h1 {{ font-size: 1.65rem; margin: 0 0 0.25rem; }}
    h2 {{ font-size: 1.1rem; margin: 0 0 0.75rem; }}
    .subtitle {{ color: var(--muted); font-size: 0.92rem; margin: 0; }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 0.75rem;
      margin-block-end: 1rem;
    }}
    .kpi, .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem 1.1rem;
    }}
    .card {{ margin-block-end: 1rem; }}
    .kpi-label {{
      font-size: 0.78rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 700; margin: 0.15rem 0; }}
    .kpi-sub {{ font-size: 0.82rem; color: var(--muted); }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1rem;
      margin-block-end: 1rem;
    }}
    .bar-svg {{ inline-size: 100%; block-size: auto; display: block; }}
    .svg-label {{ font-size: 12px; fill: var(--ink); }}
    .svg-val {{ font-size: 12px; fill: var(--muted); font-variant-numeric: tabular-nums; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      margin-block-end: 0.85rem;
      align-items: center;
    }}
    .controls input, .controls select {{
      font: inherit;
      font-size: 0.9rem;
      padding: 0.4rem 0.6rem;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--surface);
      color: var(--ink);
    }}
    .controls .count {{ margin-inline-start: auto; color: var(--muted); font-size: 0.88rem; }}
    .table-wrapper {{
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(520px, 75vh);
      container-type: inline-size;
      border: 1px solid var(--border);
      border-radius: 6px;
    }}
    table {{
      inline-size: 100%;
      min-inline-size: 640px;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 0.88rem;
      font-variant-numeric: tabular-nums;
    }}
    thead {{
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
      background: #F1F5F9;
    }}
    th, td {{
      padding: 0.5rem 0.65rem;
      border-block-end: 1px solid #E2E8F0;
      text-align: end;
      white-space: nowrap;
    }}
    th:first-child, td:first-child {{ text-align: start; }}
    tbody th {{
      position: sticky;
      inset-inline-start: 0;
      z-index: 1;
      background: var(--surface);
      font-weight: 600;
    }}
    th:has(> button) {{ padding: 0; }}
    th > button {{
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      inline-size: 100%;
      min-block-size: 32px;
      justify-content: flex-end;
      padding: 0.5rem 0.65rem;
      background: transparent;
      border: 0;
      color: inherit;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }}
    th:first-child > button {{ justify-content: flex-start; }}
    th > button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: -2px; }}
    th[aria-sort="ascending"] > button::after {{ content: " ▲"; font-size: 0.72em; }}
    th[aria-sort="descending"] > button::after {{ content: " ▼"; font-size: 0.72em; }}
    .badge {{
      display: inline-block;
      padding: 0.12rem 0.45rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .win-ml {{ background: var(--ok-bg); color: var(--ok-ink); }}
    .win-ma {{ background: var(--ma-bg); color: var(--ma-ink); }}
    .sr-only {{
      position: absolute;
      inline-size: 1px;
      block-size: 1px;
      clip-path: inset(50%);
      overflow: hidden;
      white-space: nowrap;
    }}
    @container (width < 560px) {{
      table {{ min-inline-size: 520px; font-size: 0.82rem; }}
      th, td {{ padding: 0.4rem 0.45rem; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{html.escape(page_title)}</h1>
      <p class="subtitle">{html.escape(subtitle)}</p>
    </header>

    <section class="kpis" aria-label="Key metrics">{kpi_html}</section>

    <div class="grid-2">
      <section class="card">
        <h2>Total Simulated Cost (L=1, b/h=4)</h2>
        {bar_svg}
      </section>
      <section class="card">
        <h2 id="sweep-caption">Empirical Quantile vs Newsvendor q*</h2>
        <div tabindex="0" role="region" aria-labelledby="sweep-caption" class="table-wrapper">
          <table>
            <caption class="sr-only">
              LightGBM cost-minimizing quantile vs single-period Newsvendor critical fractile
            </caption>
            <thead>
              <tr>
                <th scope="col">Cost Ratio</th>
                <th scope="col">Newsvendor q*</th>
                <th scope="col">Best Empirical q</th>
                <th scope="col">Min Cost</th>
                <th scope="col">Fill Rate</th>
              </tr>
            </thead>
            <tbody>{sweep_rows_html}</tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="card">
      <h2 id="model-caption">Model Benchmark Summary</h2>
      <div tabindex="0" role="region" aria-labelledby="model-caption" class="table-wrapper">
        <table>
          <caption class="sr-only">
            Walk-forward forecast and simulated cost metrics per model
          </caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">WAPE (P50)</th>
              <th scope="col">Pinball (q*)</th>
              <th scope="col">Coverage</th>
              <th scope="col">Fill Rate</th>
              <th scope="col">Holding Cost</th>
              <th scope="col">Stockout Cost</th>
              <th scope="col">Total Cost</th>
            </tr>
          </thead>
          <tbody>{model_rows_html}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2 id="abc-caption">ABC-XYZ Segment Breakdown (LightGBM vs MA(4)+Normal)</h2>
      <div tabindex="0" role="region" aria-labelledby="abc-caption" class="table-wrapper">
        <table>
          <caption class="sr-only">
            Forecast and simulated cost comparison by causal ABC-XYZ segment
          </caption>
          <thead>
            <tr>
              <th scope="col">Class</th>
              <th scope="col">SKUs</th>
              <th scope="col">LGB Pinball</th>
              <th scope="col">MA Pinball</th>
              <th scope="col">Pinball Delta</th>
              <th scope="col">Cost Delta</th>
              <th scope="col">LGB Win Rate</th>
            </tr>
          </thead>
          <tbody>{abc_rows_html}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2 id="sku-caption">Per-SKU Comparison (Filter and Sort)</h2>
      <div class="controls">
        <label for="sku-search" class="sr-only">Search SKU</label>
        <input id="sku-search" type="search" placeholder="Search SKU code...">
        <label for="seg-filter" class="sr-only">Filter ABC-XYZ</label>
        <select id="seg-filter">
          <option value="">All ABC-XYZ classes</option>
          {class_options}
        </select>
        <label for="win-filter" class="sr-only">Filter winner</label>
        <select id="win-filter">
          <option value="">All winners</option>
          <option value="lightgbm_quantile">LightGBM wins</option>
          <option value="moving_avg_normal">MA(4)+Normal wins</option>
        </select>
        <span class="count" id="sku-count"></span>
      </div>
      <div id="sort-status" role="status" aria-live="polite" class="sr-only"></div>
      <div tabindex="0" role="region" aria-labelledby="sku-caption" class="table-wrapper">
        <table id="sku-table">
          <caption class="sr-only">Per-SKU simulated inventory cost comparison</caption>
          <thead>
            <tr>
              <th scope="col" data-type="text">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">SKU</button>
              </th>
              <th scope="col" data-type="text">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">ABC-XYZ</button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">Train Units</button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">LGB Cost</button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">MA Cost</button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">Delta (LGB-MA)</button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">LGB Fill</button>
              </th>
              <th scope="col" data-type="text">
                <button type="button" commandfor="sku-table" command="--sort"
                  aria-description="Sortable">Winner</button>
              </th>
            </tr>
          </thead>
          <tbody>{sku_rows_html}</tbody>
        </table>
      </div>
    </section>

    {plan_section_html}
  </main>

  <script id="report-meta" type="application/json">{meta_json}</script>
  <script>
    (() => {{
      const table = document.getElementById("sku-table");
      if (!table) return;
      const tbody = table.tBodies[0];
      const status = document.getElementById("sort-status");
      const searchInput = document.getElementById("sku-search");
      const segFilter = document.getElementById("seg-filter");
      const winFilter = document.getElementById("win-filter");
      const countEl = document.getElementById("sku-count");
      const collator = new Intl.Collator(undefined, {{ numeric: true, sensitivity: "base" }});

      function applyFilters() {{
        const q = (searchInput.value || "").trim().toLowerCase();
        const seg = segFilter.value;
        const win = winFilter.value;
        let visible = 0;
        for (const row of tbody.rows) {{
          const matchQ = !q || row.dataset.sku.includes(q);
          const matchSeg = !seg || row.dataset.seg === seg;
          const matchWin = !win || row.dataset.winner === win;
          const show = matchQ && matchSeg && matchWin;
          row.hidden = !show;
          if (show) visible += 1;
        }}
        countEl.textContent = `${{visible}} of ${{tbody.rows.length}} SKUs`;
      }}

      function reorderRows(ordered) {{
        const useMoveBefore = typeof tbody.moveBefore === "function";
        for (const row of ordered) {{
          if (useMoveBefore) tbody.moveBefore(row, null);
          else tbody.appendChild(row);
        }}
      }}

      function sortBy(button) {{
        const th = button.closest("th");
        const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
        for (const header of table.tHead.rows[0].cells) header.removeAttribute("aria-sort");
        th.setAttribute("aria-sort", direction);

        const idx = th.cellIndex;
        const type = th.dataset.type || "text";
        const factor = direction === "ascending" ? 1 : -1;
        const rows = [...tbody.rows];
        const value = (row) => row.cells[idx].dataset.value ?? row.cells[idx].textContent.trim();
        rows.sort((a, b) => {{
          if (type === "number") return factor * (Number(value(a)) - Number(value(b)));
          return factor * collator.compare(value(a), value(b));
        }});
        reorderRows(rows);
        if (status) {{
          const col = button.textContent.trim();
          status.textContent = `Sorted by ${{col}}, ${{direction}}, ${{rows.length}} rows`;
        }}
      }}

      table.addEventListener("command", (event) => {{
        if (event.command === "--sort") sortBy(event.source);
      }});
      if (!("commandForElement" in HTMLButtonElement.prototype)) {{
        for (const button of table.tHead.querySelectorAll('button[command="--sort"]')) {{
          button.addEventListener("click", () => sortBy(button));
        }}
      }}

      searchInput.addEventListener("input", applyFilters);
      segFilter.addEventListener("change", applyFilters);
      winFilter.addEventListener("change", applyFilters);
      applyFilters();
    }})();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    logger.info(
        "Saved offline HTML dashboard to %s (%d bytes)", output_path, len(doc.encode("utf-8"))
    )
    return output_path
