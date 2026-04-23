"""
Customer Churn Prediction Agent — Live (Plaid-Powered)
=======================================================
Pulls live data from Plaid, predicts churn, generates
AI retention recommendations, and produces:
  - A live HTML dashboard (open in any browser)
  - A styled Excel report

Usage:
  # Set credentials first:
  export PLAID_CLIENT_ID=your_client_id
  export PLAID_SECRET=your_secret
  export ANTHROPIC_API_KEY=your_key

  # Run:
  python churn_agent_live.py
  python churn_agent_live.py --customers 100 --top_n 10
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from openpyxl.styles import Font, PatternFill
import anthropic

from plaid_connector import PlaidConnector


class LiveChurnAgent:
    """
    Full live pipeline:
      1. pull_live_data           → Plaid API
      2. preprocess               → encode + engineer features
      3. train_model              → RF + GBM + LR ensemble
      4. predict_churn            → score every customer
      5. generate_recommendations → Claude writes retention actions
      6. generate_executive_summary → Claude writes board summary
      7. export_to_excel          → styled 4-sheet workbook
      8. generate_html_dashboard  → standalone HTML file
    """

    def __init__(self, api_key: str = None, top_n: int = 10):
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.top_n = top_n
        self.scaler = StandardScaler()
        self.df: pd.DataFrame = None
        self.metrics: dict = {}
        self.recommendations: list = []
        self.executive_summary: str = ""
        self.churn_col = "Exited"
        self.feature_cols: list = []

    # ── Step 1 ────────────────────────────────
    def pull_live_data(self, n_customers: int = 50) -> "LiveChurnAgent":
        print("\n[AGENT] Pulling live data from Plaid ...")
        connector = PlaidConnector(n_synthetic_users=n_customers)
        self.df = connector.get_customer_dataframe()
        print(f"[AGENT] {len(self.df):,} customers loaded from Plaid")
        return self

    # ── Step 2 ────────────────────────────────
    def preprocess(self) -> "LiveChurnAgent":
        print("\n[AGENT] Preprocessing features ...")
        df = self.df.copy()

        drop_cols = ["CustomerId", "Surname", "RowNumber"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        le = LabelEncoder()
        for col in df.select_dtypes(include=["object"]).columns:
            if col != self.churn_col:
                df[col] = le.fit_transform(df[col].astype(str))

        # Feature engineering
        if "Balance" in df.columns and "EstimatedSalary" in df.columns:
            df["BalanceToSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
        if "DaysSinceLastTxn" in df.columns and "TxnCount_90d" in df.columns:
            df["ActivityScore"] = df["TxnCount_90d"] / (df["DaysSinceLastTxn"] + 1)
        if "IsActiveMember" in df.columns and "NumOfProducts" in df.columns:
            df["EngagementScore"] = df["IsActiveMember"] * df["NumOfProducts"]

        self.feature_cols = [c for c in df.columns if c != self.churn_col]
        X = df[self.feature_cols].fillna(0)
        y = df[self.churn_col]
        self.X_scaled = self.scaler.fit_transform(X)
        self.y = y.values
        self.df_processed = df
        print(f"[AGENT] {len(self.feature_cols)} features ready")
        return self

    # ── Step 3 ────────────────────────────────
    def train_model(self) -> "LiveChurnAgent":
        print("\n[AGENT] Training ensemble model ...")

        if len(self.X_scaled) < 20:
            print("[AGENT] Small dataset — using logistic regression only")
            model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
            model.fit(self.X_scaled, self.y)
            self.rf = self.gbm = self.lr = model
            self.feature_importance = pd.Series(
                np.abs(model.coef_[0]), index=self.feature_cols
            ).sort_values(ascending=False)
            return self

        X_train, X_test, y_train, y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.2, random_state=42,
            stratify=self.y if self.y.sum() > 5 else None
        )

        self.rf  = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")
        self.gbm = GradientBoostingClassifier(n_estimators=100, random_state=42, learning_rate=0.1)
        self.lr  = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")

        for name, m in [("Random Forest", self.rf), ("Gradient Boosting", self.gbm), ("Logistic Regression", self.lr)]:
            print(f"  → Training {name} ...")
            m.fit(X_train, y_train)

        prob = (0.5 * self.rf.predict_proba(X_test)[:, 1]
              + 0.3 * self.gbm.predict_proba(X_test)[:, 1]
              + 0.2 * self.lr.predict_proba(X_test)[:, 1])
        pred = (prob >= 0.5).astype(int)

        self.metrics = {
            "auc_roc":   round(float(roc_auc_score(y_test, prob)), 4) if y_test.sum() > 0 else 0,
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_test, pred, zero_division=0)), 4),
        }
        self.feature_importance = pd.Series(
            self.rf.feature_importances_, index=self.feature_cols
        ).sort_values(ascending=False)

        print(f"[AGENT] AUC-ROC: {self.metrics['auc_roc']}  |  F1: {self.metrics['f1']}")
        return self

    # ── Step 4 ────────────────────────────────
    def predict_churn(self) -> "LiveChurnAgent":
        print("\n[AGENT] Scoring all customers ...")
        prob = (0.5 * self.rf.predict_proba(self.X_scaled)[:, 1]
              + 0.3 * self.gbm.predict_proba(self.X_scaled)[:, 1]
              + 0.2 * self.lr.predict_proba(self.X_scaled)[:, 1])

        self.df["churn_probability"]     = prob
        self.df["churn_probability_pct"] = (prob * 100).round(1)
        self.df["churn_risk"] = pd.cut(prob, bins=[0, 0.3, 0.6, 1.0],
                                        labels=["Low", "Medium", "High"])
        self.df["predicted_churn"] = (prob >= 0.5).astype(int)

        print(f"[AGENT] High risk: {(self.df['churn_risk']=='High').sum():,}  "
              f"| Medium: {(self.df['churn_risk']=='Medium').sum():,}  "
              f"| Low: {(self.df['churn_risk']=='Low').sum():,}")
        return self

    # ── Step 5 ────────────────────────────────
    def generate_recommendations(self) -> "LiveChurnAgent":
        print(f"\n[AGENT] Generating AI recommendations for top {self.top_n} at-risk customers ...")
        top_customers = self.df.nlargest(self.top_n, "churn_probability")

        profile_cols = [c for c in ["Age", "Balance", "NumOfProducts", "IsActiveMember",
                                     "Tenure", "Geography", "TxnCount_90d",
                                     "DaysSinceLastTxn", "churn_probability_pct"] if c in top_customers.columns]

        for i, (idx, row) in enumerate(top_customers.iterrows()):
            profile = {k: round(v, 2) if isinstance(v, float) else v
                       for k, v in row[profile_cols].items()}
            prompt = f"""You are a senior bank retention specialist.

A customer is flagged as HIGH CHURN RISK.

Profile:
{json.dumps(profile, indent=2)}

Write exactly 3 bullet points — specific retention actions for this customer.
Each bullet: what to offer, which channel to use, and why it fits this profile.
Be direct. No fluff. Max 2 sentences per bullet."""

            response = self.client.messages.create(
                model="claude-opus-4-6",
                max_tokens=250,
                messages=[{"role": "user", "content": prompt}],
            )
            self.recommendations.append({
                "rank":              i + 1,
                "customer_id":       int(row.get("CustomerId", idx)),
                "churn_probability": float(row["churn_probability_pct"]),
                "profile":           profile,
                "recommendation":    response.content[0].text.strip(),
            })
            print(f"  → {i+1}/{self.top_n} done")
        return self

    # ── Step 6 ────────────────────────────────
    def generate_executive_summary(self) -> "LiveChurnAgent":
        print("\n[AGENT] Generating executive summary ...")
        total     = len(self.df)
        predicted = int(self.df["predicted_churn"].sum())
        high_risk = int((self.df["churn_risk"] == "High").sum())
        avg_bal   = float(self.df[self.df["predicted_churn"] == 1]["Balance"].mean()) if "Balance" in self.df.columns else 5000
        rev_risk  = int(predicted * max(avg_bal * 0.05, 500))

        self.summary_data = {
            "total_customers":            total,
            "churn_rate_pct":             round(self.df[self.churn_col].mean() * 100, 1),
            "predicted_churners":         predicted,
            "high_risk":                  high_risk,
            "medium_risk":                int((self.df["churn_risk"] == "Medium").sum()),
            "low_risk":                   int((self.df["churn_risk"] == "Low").sum()),
            "revenue_at_risk":            rev_risk,
            "model_auc":                  self.metrics.get("auc_roc", 0),
            "top_drivers":                self.feature_importance.head(5).to_dict(),
            "data_source":                "Plaid API (live)",
            "generated_at":               datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        prompt = f"""You are a Chief Analytics Officer presenting live churn analysis to the board.

Live Data Results (from Plaid API):
{json.dumps(self.summary_data, indent=2)}

Write a 4-paragraph board-ready executive summary:
1. Current churn situation and revenue risk
2. Key drivers of churn from live customer data
3. Model confidence and data quality assessment
4. Top 3 recommended immediate actions with expected impact

Professional tone. Specific numbers. No bullet points — flowing paragraphs only."""

        response = self.client.messages.create(
            model="claude-opus-4-6",
            max_tokens=700,
            messages=[{"role": "user", "content": prompt}],
        )
        self.executive_summary = response.content[0].text.strip()
        return self

    # ── Step 7 ────────────────────────────────
    def export_to_excel(self, path: str = "churn_live_report.xlsx") -> "LiveChurnAgent":
        print(f"\n[AGENT] Exporting Excel → '{path}' ...")
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            self.df.sort_values("churn_probability", ascending=False).to_excel(
                writer, sheet_name="All Customers", index=False)
            self.df[self.df["churn_risk"] == "High"].sort_values(
                "churn_probability", ascending=False).to_excel(
                writer, sheet_name="High Risk", index=False)
            rec_rows = [{"Rank": r["rank"], "Churn %": r["churn_probability"],
                         "Recommendation": r["recommendation"], **r["profile"]}
                        for r in self.recommendations]
            pd.DataFrame(rec_rows).to_excel(writer, sheet_name="Retention Actions", index=False)
            pd.DataFrame([
                ("Total Customers",     self.summary_data["total_customers"]),
                ("Predicted Churners",  self.summary_data["predicted_churners"]),
                ("High Risk",           self.summary_data["high_risk"]),
                ("Revenue at Risk ($)", self.summary_data["revenue_at_risk"]),
                ("AUC-ROC",             self.metrics.get("auc_roc", "N/A")),
                ("Data Source",         "Plaid API (live)"),
                ("Generated",           self.summary_data["generated_at"]),
                ("Executive Summary",   self.executive_summary),
            ], columns=["Metric", "Value"]).to_excel(writer, sheet_name="Summary", index=False)

            wb = writer.book
            colors = {"All Customers": "1A237E", "High Risk": "C00000",
                      "Retention Actions": "E65100", "Summary": "1B5E20"}
            for sheet, color in colors.items():
                if sheet in wb.sheetnames:
                    ws = wb[sheet]
                    fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
                    for cell in ws[1]:
                        cell.fill = fill
                        cell.font = Font(color="FFFFFF", bold=True)
                    for col in ws.columns:
                        w = max((len(str(c.value)) for c in col if c.value), default=10)
                        ws.column_dimensions[col[0].column_letter].width = min(w + 4, 60)
        print(f"[AGENT] Excel saved → '{path}'")
        return self

    # ── Step 8 ────────────────────────────────
    def generate_html_dashboard(self, path: str = "churn_dashboard.html") -> "LiveChurnAgent":
        print(f"\n[AGENT] Generating HTML dashboard → '{path}' ...")

        s = self.summary_data
        m = self.metrics

        # Chart data
        risk_counts = [s["high_risk"], s["medium_risk"], s["low_risk"]]

        geo_churn = {}
        if "Geography" in self.df.columns:
            geo_churn = self.df.groupby("Geography")["predicted_churn"].mean().mul(100).round(1).to_dict()

        age_bins   = ["18-30", "31-40", "41-50", "51-60", "61+"]
        age_edges  = [18, 31, 41, 51, 61, 100]
        age_churn  = []
        if "Age" in self.df.columns:
            for lo, hi in zip(age_edges, age_edges[1:]):
                mask = (self.df["Age"] >= lo) & (self.df["Age"] < hi)
                rate = self.df[mask]["predicted_churn"].mean() * 100 if mask.sum() else 0
                age_churn.append(round(rate, 1))

        top5_features = list(self.feature_importance.head(5).index)
        top5_scores   = [round(v * 100, 1) for v in self.feature_importance.head(5).values]

        top_customers_html = ""
        for rec in self.recommendations:
            prob    = rec["churn_probability"]
            color   = "#ef4444" if prob >= 70 else "#f97316" if prob >= 40 else "#22c55e"
            rec_html = rec["recommendation"].replace("\n", "<br>")
            top_customers_html += f"""
            <tr>
              <td style="padding:12px 16px;font-weight:600">#{rec['rank']}</td>
              <td style="padding:12px 16px">{rec['customer_id']}</td>
              <td style="padding:12px 16px">
                <span style="background:{color};color:white;padding:3px 10px;border-radius:20px;font-size:13px;font-weight:600">
                  {prob}%
                </span>
              </td>
              <td style="padding:12px 16px;font-size:13px;line-height:1.6">{rec_html}</td>
            </tr>"""

        exec_summary_html = self.executive_summary.replace("\n\n", "</p><p>").replace("\n", " ")

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Customer Churn Dashboard — Live</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: #0f172a; color: #e2e8f0; min-height: 100vh; }}
    .header {{ background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%);
               padding: 32px 40px; border-bottom: 1px solid #1e293b; }}
    .header h1 {{ font-size: 26px; font-weight: 700; color: #f8fafc; }}
    .header p  {{ color: #94a3b8; font-size: 14px; margin-top: 4px; }}
    .live-badge {{ display: inline-flex; align-items: center; gap: 6px;
                   background: #052e16; color: #4ade80; border: 1px solid #166534;
                   padding: 4px 12px; border-radius: 20px; font-size: 12px;
                   font-weight: 600; margin-top: 10px; }}
    .live-dot {{ width: 8px; height: 8px; background: #4ade80;
                 border-radius: 50%; animation: pulse 1.5s infinite; }}
    @keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:0.3}} }}
    .container {{ max-width: 1280px; margin: 0 auto; padding: 32px 40px; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 32px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 24px; }}
    .card-label {{ font-size: 12px; color: #64748b; font-weight: 600;
                   text-transform: uppercase; letter-spacing: 0.05em; }}
    .card-value {{ font-size: 32px; font-weight: 700; margin: 8px 0 4px; }}
    .card-sub   {{ font-size: 13px; color: #64748b; }}
    .red    {{ color: #ef4444; }}
    .orange {{ color: #f97316; }}
    .green  {{ color: #4ade80; }}
    .blue   {{ color: #60a5fa; }}
    .charts {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; margin-bottom: 32px; }}
    .chart-card {{ background: #1e293b; border: 1px solid #334155;
                   border-radius: 12px; padding: 24px; }}
    .chart-card h3 {{ font-size: 14px; font-weight: 600; color: #94a3b8;
                      margin-bottom: 20px; text-transform: uppercase; letter-spacing: 0.05em; }}
    .section {{ background: #1e293b; border: 1px solid #334155;
                border-radius: 12px; padding: 28px; margin-bottom: 24px; }}
    .section h2 {{ font-size: 18px; font-weight: 700; margin-bottom: 20px;
                   color: #f8fafc; border-bottom: 1px solid #334155; padding-bottom: 14px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    thead tr {{ background: #0f172a; }}
    thead th {{ padding: 12px 16px; text-align: left; font-size: 12px;
                color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }}
    tbody tr {{ border-top: 1px solid #334155; }}
    tbody tr:hover {{ background: #0f172a; }}
    .exec-summary {{ line-height: 1.8; color: #cbd5e1; font-size: 15px; }}
    .exec-summary p {{ margin-bottom: 16px; }}
    .model-grid {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 16px; }}
    .metric-pill {{ background: #0f172a; border: 1px solid #334155;
                    border-radius: 8px; padding: 16px; text-align: center; }}
    .metric-pill .val {{ font-size: 24px; font-weight: 700; color: #60a5fa; }}
    .metric-pill .lbl {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
    .footer {{ text-align: center; padding: 24px; color: #475569; font-size: 13px;
               border-top: 1px solid #1e293b; margin-top: 8px; }}
  </style>
</head>
<body>

<div class="header">
  <h1>Customer Churn Intelligence Dashboard</h1>
  <p>Powered by Plaid API · scikit-learn · Claude AI</p>
  <div class="live-badge"><div class="live-dot"></div> LIVE DATA — {s['generated_at']}</div>
</div>

<div class="container">

  <!-- Summary Cards -->
  <div class="cards">
    <div class="card">
      <div class="card-label">Total Customers</div>
      <div class="card-value blue">{s['total_customers']:,}</div>
      <div class="card-sub">Analysed from Plaid</div>
    </div>
    <div class="card">
      <div class="card-label">Predicted to Churn</div>
      <div class="card-value red">{s['predicted_churners']:,}</div>
      <div class="card-sub">{s['churn_rate_pct']}% of portfolio</div>
    </div>
    <div class="card">
      <div class="card-label">High Risk Customers</div>
      <div class="card-value orange">{s['high_risk']:,}</div>
      <div class="card-sub">Churn probability &gt; 60%</div>
    </div>
    <div class="card">
      <div class="card-label">Revenue at Risk</div>
      <div class="card-value red">${s['revenue_at_risk']:,}</div>
      <div class="card-sub">Estimated lifetime value</div>
    </div>
  </div>

  <!-- Charts -->
  <div class="charts">
    <div class="chart-card">
      <h3>Risk Distribution</h3>
      <canvas id="riskChart"></canvas>
    </div>
    <div class="chart-card">
      <h3>Churn Rate by Geography</h3>
      <canvas id="geoChart"></canvas>
    </div>
    <div class="chart-card">
      <h3>Top Churn Drivers</h3>
      <canvas id="featureChart"></canvas>
    </div>
  </div>

  <!-- Churn by Age -->
  <div class="section" style="margin-bottom:24px">
    <h2>Churn Rate by Age Group</h2>
    <canvas id="ageChart" style="max-height:200px"></canvas>
  </div>

  <!-- Model Performance -->
  <div class="section">
    <h2>Model Performance</h2>
    <div class="model-grid">
      <div class="metric-pill"><div class="val">{m.get('auc_roc', 'N/A')}</div><div class="lbl">AUC-ROC</div></div>
      <div class="metric-pill"><div class="val">{m.get('precision', 'N/A')}</div><div class="lbl">Precision</div></div>
      <div class="metric-pill"><div class="val">{m.get('recall', 'N/A')}</div><div class="lbl">Recall</div></div>
      <div class="metric-pill"><div class="val">{m.get('f1', 'N/A')}</div><div class="lbl">F1 Score</div></div>
    </div>
  </div>

  <!-- At-Risk Customers Table -->
  <div class="section">
    <h2>Top At-Risk Customers — AI Retention Actions</h2>
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Customer ID</th>
          <th>Churn Risk</th>
          <th>Recommended Action (Claude)</th>
        </tr>
      </thead>
      <tbody>
        {top_customers_html}
      </tbody>
    </table>
  </div>

  <!-- Executive Summary -->
  <div class="section">
    <h2>Executive Summary (Claude AI)</h2>
    <div class="exec-summary">
      <p>{exec_summary_html}</p>
    </div>
  </div>

</div>

<div class="footer">
  Generated by Customer Churn Agent · Data Source: Plaid API · AI: Anthropic Claude · {s['generated_at']}
</div>

<script>
const chartDefaults = {{
  color: '#94a3b8',
  plugins: {{ legend: {{ labels: {{ color: '#94a3b8' }} }} }},
  scales: {{
    x: {{ ticks: {{ color: '#64748b' }}, grid: {{ color: '#1e293b' }} }},
    y: {{ ticks: {{ color: '#64748b' }}, grid: {{ color: '#1e293b' }} }},
  }}
}};

// Risk Distribution Doughnut
new Chart(document.getElementById('riskChart'), {{
  type: 'doughnut',
  data: {{
    labels: ['High Risk', 'Medium Risk', 'Low Risk'],
    datasets: [{{ data: {risk_counts},
      backgroundColor: ['#ef4444', '#f97316', '#22c55e'],
      borderWidth: 0 }}]
  }},
  options: {{ plugins: {{ legend: {{ labels: {{ color: '#94a3b8' }} }} }}, cutout: '65%' }}
}});

// Geography Bar Chart
new Chart(document.getElementById('geoChart'), {{
  type: 'bar',
  data: {{
    labels: {json.dumps(list(geo_churn.keys()))},
    datasets: [{{ label: 'Churn Rate (%)',
      data: {json.dumps(list(geo_churn.values()))},
      backgroundColor: '#3b82f6', borderRadius: 6 }}]
  }},
  options: {{ ...chartDefaults, plugins: {{ legend: {{ display: false }} }} }}
}});

// Feature Importance Horizontal Bar
new Chart(document.getElementById('featureChart'), {{
  type: 'bar',
  data: {{
    labels: {json.dumps(top5_features)},
    datasets: [{{ label: 'Importance (%)',
      data: {json.dumps(top5_scores)},
      backgroundColor: ['#a855f7','#8b5cf6','#7c3aed','#6d28d9','#5b21b6'],
      borderRadius: 6 }}]
  }},
  options: {{ indexAxis: 'y', ...chartDefaults, plugins: {{ legend: {{ display: false }} }} }}
}});

// Age Group Bar Chart
new Chart(document.getElementById('ageChart'), {{
  type: 'bar',
  data: {{
    labels: {json.dumps(age_bins)},
    datasets: [{{ label: 'Churn Rate (%)',
      data: {json.dumps(age_churn)},
      backgroundColor: '#0ea5e9', borderRadius: 6 }}]
  }},
  options: {{ ...chartDefaults, plugins: {{ legend: {{ display: false }} }} }}
}});
</script>
</body>
</html>"""

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"[AGENT] HTML dashboard saved → '{path}'")
        print(f"[AGENT] Open it with:  open {path}")
        return self

    # ── Full pipeline ─────────────────────────
    def run(self, n_customers: int = 50,
            excel_path: str = "churn_live_report.xlsx",
            html_path: str  = "churn_dashboard.html"):
        return (
            self
            .pull_live_data(n_customers)
            .preprocess()
            .train_model()
            .predict_churn()
            .generate_recommendations()
            .generate_executive_summary()
            .export_to_excel(excel_path)
            .generate_html_dashboard(html_path)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Customer Churn Agent (Plaid-powered)")
    parser.add_argument("--customers", type=int, default=50,
                        help="Number of Plaid customers to pull (default: 50)")
    parser.add_argument("--top_n",     type=int, default=10,
                        help="Customers to generate AI recommendations for (default: 10)")
    parser.add_argument("--excel",     default="churn_live_report.xlsx")
    parser.add_argument("--html",      default="churn_dashboard.html")
    args = parser.parse_args()

    agent = LiveChurnAgent(top_n=args.top_n)
    agent.run(n_customers=args.customers, excel_path=args.excel, html_path=args.html)
