import os
import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

# =====================================================================
# PAGE CONFIG & HEADER
# =====================================================================
st.set_page_config(page_title="AI Football Predictor Pro", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Predictor & Diagnosis System")
st.caption("1. Dixon-Coles Goal Modeling • 2. Feature Engineering • 3. Odds Anomaly Detection • 4. Post-Match Diagnosis")

# =====================================================================
# API DATA FETCHER (Optional Auto-Fill from football-data.org)
# =====================================================================
LEAGUES = {
    "Manual Input (ကိုယ်တိုင်ထည့်မည်)": "MANUAL",
    "Premier League (PL)": "PL",
    "La Liga (PD)": "PD",
    "Bundesliga (BL1)": "BL1",
    "Serie A (SA)": "SA",
    "Ligue 1 (FL1)": "FL1",
    "Champions League (CL)": "CL",
    "Championship (ELC)": "ELC"
}

api_token = ""
try:
    api_token = st.secrets.get("FOOTBALL_DATA_TOKEN", "") or st.secrets.get("API_TOKEN", "")
except Exception:
    pass
if not api_token:
    api_token = os.environ.get("FOOTBALL_DATA_TOKEN", "")

@st.cache_data(ttl=3600)
def fetch_standings_stats(league_code, token):
    if not token or league_code == "MANUAL":
        return {}
    url = f"https://football-data.org{league_code}/standings"
    headers = {"X-Auth-Token": token}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return {}
        data = r.json()
        stats = {}
        for st_group in data.get("standings", []):
            if st_group.get("type") == "TOTAL":
                for row in st_group.get("table", []):
                    name = row["team"]["name"]
                    played = max(row.get("playedGames", 1), 1)
                    form_str = row.get("form", "") or ""
                    # Form W/D/L မှ 0-100 Rating ပြောင်းလဲခြင်း
                    pts = sum(3 if c == 'W' else (1 if c == 'D' else 0) for c in form_str.replace(",", ""))
                    max_pts = max(len(form_str.replace(",", "")) * 3, 1)
                    form_rating = round((pts / max_pts) * 100) if form_str else 50
                    stats[name] = {
                        "gf": round(row.get("goalsFor", 0) / played, 2),
                        "ga": round(row.get("goalsAgainst", 0) / played, 2),
                        "form": form_rating
                    }
        return stats
    except Exception:
        return {}

# =====================================================================
# CORE AI ENGINE FUNCTIONS (4 PILLARS)
# =====================================================================
def dixon_coles_rho(x, y, lambda_x, lambda_y, rho=-0.13):
    """Dixon-Coles Low-Score Correlation Adjustment (0-0, 1-0, 0-1, 1-1 တိကျမှု မြှင့်တင်ခြင်း)"""
    if x == 0 and y == 0:
        return 1 - (lambda_x * lambda_y * rho)
    elif x == 0 and y == 1:
        return 1 + (lambda_x * rho)
    elif x == 1 and y == 0:
        return 1 + (lambda_y * rho)
    elif x == 1 and y == 1:
        return 1 - rho
    return 1.0

def run_ai_prediction(h_data, a_data, weights, market_data):
    # --- PILLAR 2: FEATURE ENGINEERING (Weighted Multi-Factor Combination) ---
    # 1. Actual Goals vs xG Blend
    w_xg = weights["xg"]
    h_att_base = (h_data["gf"] * (1 - w_xg)) + (h_data["xg"] * w_xg)
    h_def_base = (h_data["ga"] * (1 - w_xg)) + (h_data["xga"] * w_xg)
    a_att_base = (a_data["gf"] * (1 - w_xg)) + (a_data["xg"] * w_xg)
    a_def_base = (a_data["ga"] * (1 - w_xg)) + (a_data["xga"] * w_xg)

    # 2. Form Multiplier (50% = Neutral 1.0)
    h_form_mult = 1.0 + ((h_data["form"] - 50) / 100.0) * weights["form"]
    a_form_mult = 1.0 + ((a_data["form"] - 50) / 100.0) * weights["form"]

    # 3. H2H Advantage Multiplier
    h_h2h_mult = 1.0 + (h_data["h2h_edge"] / 100.0) * weights["h2h"]
    a_h2h_mult = 1.0 - (h_data["h2h_edge"] / 100.0) * weights["h2h"]

    # 4. Home Advantage & Expected Goals (Lambda)
    lg_avg = 1.42
    lam_h = (h_att_base / lg_avg) * (a_def_base / lg_avg) * lg_avg * weights["home_adv"] * h_form_mult * h_h2h_mult
    lam_a = (a_att_base / lg_avg) * (h_def_base / lg_avg) * lg_avg * a_form_mult * a_h2h_mult

    # 5. Lineup / Injury Adjustments
    if h_data["att_out"]: lam_h *= 0.85
    if h_data["def_out"]: lam_a *= 1.15
    if a_data["att_out"]: lam_a *= 0.85
    if a_data["def_out"]: lam_h *= 1.15

    lam_h = max(lam_h, 0.15)
    lam_a = max(lam_a, 0.15)

    # --- PILLAR 1: GOAL MODELING (Dixon-Coles Adjusted Poisson Matrix) ---
    max_g = 9
    matrix = np.zeros((max_g, max_g))
    for i in range(max_g):
        for j in range(max_g):
            base_p = poisson.pmf(i, lam_h) * poisson.pmf(j, lam_a)
            dc_corr = dixon_coles_rho(i, j, lam_h, lam_a)
            matrix[i, j] = base_p * dc_corr

    matrix /= np.sum(matrix)  # Normalize probabilities to 100%

    prob_h = np.sum(np.tril(matrix, -1)) * 100
    prob_d = np.sum(np.diag(matrix)) * 100
    prob_a = np.sum(np.triu(matrix, 1)) * 100
    prob_o25 = sum(matrix[i, j] for i in range(max_g) for j in range(max_g) if i + j > 2.5) * 100
    prob_u25 = 100.0 - prob_o25
    prob_btts = sum(matrix[i, j] for i in range(max_g) for j in range(max_g) if i > 0 and j > 0) * 100
    fair_ah = lam_h - lam_a

    # Top 3 Most Likely Scorelines
    flat_indices = np.argsort(matrix.ravel())[::-1][:3]
    top_scores = []
    for idx in flat_indices:
        r, c = divmod(idx, max_g)
        top_scores.append(f"{r}-{c} ({matrix[r, c]*100:.1f}%)")

    # --- PILLAR 3: ODDS MOVEMENT & ANOMALY DETECTION ---
    target = market_data["target"]
    sel_prob = prob_h if target == "Home Win" else (prob_d if target == "Draw" else prob_a)
    
    open_imp = (1.0 / market_data["open_odds"]) * 100
    curr_imp = (1.0 / market_data["curr_odds"]) * 100
    shift = curr_imp - open_imp
    edge = sel_prob - curr_imp
    fair_odds = round(100.0 / max(sel_prob, 1.0), 2)

    # Anomaly & Value Detection Rules
    if edge >= 5.0 and shift >= 3.5:
        status = "🔥 ANOMALY + VALUE: Sharp Money & AI Aligned (Top Pick)"
    elif shift >= 6.0 and edge < 0:
        status = "⚠️ STEAM TRAP: Heavy Market Drop but AI Sees No Value"
    elif edge >= 5.0:
        status = "✅ PURE VALUE: AI Probability > Market Odds (+EV)"
    elif shift >= 5.0:
        status = "⚡ STEAM MOVE: Unusual Market Odds Drop Detected"
    elif edge <= -5.0:
        status = "❌ OVERVALUED: Market Odds Too Low (Avoid)"
    else:
        status = "⚖️ NORMAL MARKET: Fairly Priced"

    return {
        "lam_h": lam_h, "lam_a": lam_a,
        "prob_h": prob_h, "prob_d": prob_d, "prob_a": prob_a,
        "prob_o25": prob_o25, "prob_u25": prob_u25, "prob_btts": prob_btts,
        "fair_ah": fair_ah, "top_scores": top_scores, "matrix": matrix,
        "sel_prob": sel_prob, "fair_odds": fair_odds,
        "curr_imp": curr_imp, "shift": shift, "edge": edge, "status": status
    }

# =====================================================================
# SIDEBAR: FEATURE WEIGHTS & FINE-TUNING (Tied to Pillar 2 & 4)
# =====================================================================
with st.sidebar:
    st.header("⚙️ Model Feature Weights")
    st.caption("Post-Match Diagnosis ရလဒ်များအပေါ် မူတည်၍ မော်ဒယ် အလေးချိန်များကို ချိန်ညှိနိုင်ပါသည်။")
    w_xg = st.slider("xG Weight (vs Actual Goals)", 0.0, 1.0, 0.65, 0.05)
    w_form = st.slider("Recent Form Impact", 0.0, 0.5, 0.20, 0.05)
    w_h2h = st.slider("H2H History Impact", 0.0, 0.5, 0.15, 0.05)
    w_home_adv = st.slider("Home Advantage Multiplier", 1.00, 1.30, 1.12, 0.02)

    weights = {"xg": w_xg, "form": w_form, "h2h": w_h2h, "home_adv": w_home_adv}

# =====================================================================
# MAIN TABS: PREDICTION ENGINE vs POST-MATCH DIAGNOSIS
# =====================================================================
tab_pred, tab_diag = st.tabs([
    "🎯 1-3. AI Match Predictor & Market Scanner",
    "🩺 4. Post-Match Diagnosis (Error Analysis)"
])

# ---------------------------------------------------------------------
# TAB 1: PILLARS 1, 2, 3
# ---------------------------------------------------------------------
with tab_pred:
    # League & API Auto-Fill Bar
    c_lg, c_tk = st.columns([2, 1])
    with c_lg:
        selected_lg = st.selectbox("Select League (Auto-Fill Stats or Manual)", list(LEAGUES.keys()))
    with c_tk:
        if LEAGUES[selected_lg] != "MANUAL" and not api_token:
            api_token = st.text_input("Football-Data API Token", type="password")

    api_teams = fetch_standings_stats(LEAGUES[selected_lg], api_token)
    team_list = sorted(list(api_teams.keys()))

    # Feature Engineering Inputs (Home vs Away)
    col_h, col_a = st.columns(2)
    with col_h:
        st.subheader("🏠 Home Team Features")
        if team_list:
            h_name = st.selectbox("Home Team", team_list, index=0)
            def_hgf, def_hga, def_hform = api_teams[h_name]["gf"], api_teams[h_name]["ga"], api_teams[h_name]["form"]
        else:
            h_name = st.text_input("Home Team Name", "Arsenal")
            def_hgf, def_hga, def_hform = 2.10, 0.90, 75

        h_gf = st.number_input("Home Avg Goals For", 0.0, 5.0, float(def_hgf), 0.05, key=f"hgf_{h_name}")
        h_ga = st.number_input("Home Avg Goals Against", 0.0, 5.0, float(def_hga), 0.05, key=f"hga_{h_name}")
        h_xg = st.number_input("Home Avg xG (Expected Goals)", 0.0, 5.0, float(def_hgf), 0.05, key=f"hxg_{h_name}")
        h_xga = st.number_input("Home Avg xGA (Expected Goals Against)", 0.0, 5.0, float(def_hga), 0.05, key=f"hxga_{h_name}")
        h_form = st.slider("Home Current Form (0-100%)", 0, 100, int(def_hform), key=f"hform_{h_name}")
