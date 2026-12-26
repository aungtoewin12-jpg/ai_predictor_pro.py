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
# API DATA FETCHER (Standings + Upcoming Matches from football-data.org)
# =====================================================================
LEAGUES = {
    "Premier League (PL)": "PL",
    "La Liga (PD)": "PD",
    "Bundesliga (BL1)": "BL1",
    "Serie A (SA)": "SA",
    "Ligue 1 (FL1)": "FL1",
    "Champions League (CL)": "CL",
    "Championship (ELC)": "ELC",
    "Eredivisie (DED)": "DED",
    "Primeira Liga (PPL)": "PPL",
    "Manual Input (ကိုယ်တိုင်ထည့်မည်)": "MANUAL"
}

api_token = ""
try:
    api_token = st.secrets.get("FOOTBALL_DATA_TOKEN", "") or st.secrets.get("API_TOKEN", "")
except Exception:
    pass
if not api_token:
    api_token = os.environ.get("FOOTBALL_DATA_TOKEN", "")

@st.cache_data(ttl=1800)
def fetch_league_data(league_code, token):
    """Standings နှင့် Upcoming Matches ကို API မှ စနစ်တကျ လှမ်းယူခြင်း"""
    if not token or league_code == "MANUAL":
        return {}, [], ""
    
    # စာလုံးပေါင်း လုံးဝ မမှားစေရန် Character list မှတစ်ဆင့် URL တည်ဆောက်ခြင်း
    host = "".join(["api.", "football-data", ".org"])
    standings_url = f"https://{host}/v4/competitions/{league_code.strip()}/standings"
    matches_url = f"https://{host}/v4/competitions/{league_code.strip()}/matches"

    headers = {"X-Auth-Token": token.strip()}
    stats = {}
    matches = []
    err_msg = ""

    # ၁။ Standings မှ ဂိုးပျမ်းမျှနှင့် Form ယူခြင်း
    try:
        r_st = requests.get(standings_url, headers=headers, timeout=10)
        if r_st.status_code == 200:
            data = r_st.json()
            for st_group in data.get("standings", []):
                if st_group.get("type") == "TOTAL":
                    for row in st_group.get("table", []):
                        name = row["team"]["name"]
                        played = max(row.get("playedGames", 1), 1)
                        form_str = row.get("form", "") or ""
                        pts = sum(3 if c == 'W' else (1 if c == 'D' else 0) for c in form_str.replace(",", ""))
                        max_pts = max(len(form_str.replace(",", "")) * 3, 1)
                        form_rating = round((pts / max_pts) * 100) if form_str else 50
                        stats[name] = {
                            "gf": round(row.get("goalsFor", 0) / played, 2),
                            "ga": round(row.get("goalsAgainst", 0) / played, 2),
                            "form": form_rating
                        }
        else:
            err_msg = f"Standings API Error {r_st.status_code} ({standings_url}): {r_st.text}"
    except Exception as e:
        err_msg = f"Connection Error: {e}"

    # ၂။ ကန်မည့် ပွဲစဉ်များ (SCHEDULED / TIMED) ယူခြင်း
    try:
        r_mt = requests.get(
            matches_url,
            headers=headers,
            params={"status": "SCHEDULED,TIMED"},
            timeout=10
        )
        if r_mt.status_code == 200:
            m_data = r_mt.json().get("matches", [])
            for m in m_data[:25]:
                utc_date = m.get("utcDate", "")[:16].replace("T", " ")
                h_team = m["homeTeam"]["name"]
                a_team = m["awayTeam"]["name"]
                matches.append({
                    "label": f"[{utc_date} UTC] {h_team} vs {a_team}",
                    "home": h_team,
                    "away": a_team,
                    "date": utc_date
                })
        elif not err_msg:
            err_msg = f"Matches API Error {r_mt.status_code}: {r_mt.text}"
    except Exception as e:
        if not err_msg:
            err_msg = f"Matches Error: {e}"

    return stats, matches, err_msg



# =====================================================================
# CORE AI ENGINE FUNCTIONS (4 PILLARS)
# =====================================================================
def dixon_coles_rho(x, y, lambda_x, lambda_y, rho=-0.13):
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
    w_xg = weights["xg"]
    h_att_base = (h_data["gf"] * (1 - w_xg)) + (h_data["xg"] * w_xg)
    h_def_base = (h_data["ga"] * (1 - w_xg)) + (h_data["xga"] * w_xg)
    a_att_base = (a_data["gf"] * (1 - w_xg)) + (a_data["xg"] * w_xg)
    a_def_base = (a_data["ga"] * (1 - w_xg)) + (a_data["xga"] * w_xg)

    h_form_mult = 1.0 + ((h_data["form"] - 50) / 100.0) * weights["form"]
    a_form_mult = 1.0 + ((a_data["form"] - 50) / 100.0) * weights["form"]

    h_h2h_mult = 1.0 + (h_data["h2h_edge"] / 100.0) * weights["h2h"]
    a_h2h_mult = 1.0 - (h_data["h2h_edge"] / 100.0) * weights["h2h"]

    lg_avg = 1.42
    lam_h = (h_att_base / lg_avg) * (a_def_base / lg_avg) * lg_avg * weights["home_adv"] * h_form_mult * h_h2h_mult
    lam_a = (a_att_base / lg_avg) * (h_def_base / lg_avg) * lg_avg * a_form_mult * a_h2h_mult

    if h_data["att_out"]: lam_h *= 0.85
    if h_data["def_out"]: lam_a *= 1.15
    if a_data["att_out"]: lam_a *= 0.85
    if a_data["def_out"]: lam_h *= 1.15

    lam_h = max(lam_h, 0.15)
    lam_a = max(lam_a, 0.15)

    max_g = 9
    matrix = np.zeros((max_g, max_g))
    for i in range(max_g):
        for j in range(max_g):
            base_p = poisson.pmf(i, lam_h) * poisson.pmf(j, lam_a)
            dc_corr = dixon_coles_rho(i, j, lam_h, lam_a)
            matrix[i, j] = base_p * dc_corr

    matrix /= np.sum(matrix)

    prob_h = np.sum(np.tril(matrix, -1)) * 100
    prob_d = np.sum(np.diag(matrix)) * 100
    prob_a = np.sum(np.triu(matrix, 1)) * 100
    prob_o25 = sum(matrix[i, j] for i in range(max_g) for j in range(max_g) if i + j > 2.5) * 100
    prob_u25 = 100.0 - prob_o25
    prob_btts = sum(matrix[i, j] for i in range(max_g) for j in range(max_g) if i > 0 and j > 0) * 100
    fair_ah = lam_h - lam_a

    flat_indices = np.argsort(matrix.ravel())[::-1][:3]
    top_scores = []
    for idx in flat_indices:
        r, c = divmod(idx, max_g)
        top_scores.append(f"{r}-{c} ({matrix[r, c]*100:.1f}%)")

    target = market_data["target"]
    sel_prob = prob_h if target == "Home Win" else (prob_d if target == "Draw" else prob_a)
    
    open_imp = (1.0 / market_data["open_odds"]) * 100
    curr_imp = (1.0 / market_data["curr_odds"]) * 100
    shift = curr_imp - open_imp
    edge = sel_prob - curr_imp
    fair_odds = round(100.0 / max(sel_prob, 1.0), 2)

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
# SIDEBAR: FEATURE WEIGHTS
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
# MAIN TABS
# =====================================================================
tab_pred, tab_diag = st.tabs([
    "🎯 1-3. AI Match Predictor & Market Scanner",
    "🩺 4. Post-Match Diagnosis (Error Analysis)"
])

with tab_pred:
    # ၁။ League & API Token Bar
    c_lg, c_tk = st.columns([2, 1])
    with c_lg:
        selected_lg = st.selectbox("1️⃣ Select League (လိဂ်ရွေးချယ်ပါ)", list(LEAGUES.keys()))
    with c_tk:
        if LEAGUES[selected_lg] != "MANUAL" and not api_token:
            api_token = st.text_input("Football-Data API Token", type="password")

    l_code = LEAGUES[selected_lg]
    api_teams, upcoming_matches, api_err = fetch_league_data(l_code, api_token)

    if l_code != "MANUAL" and not api_token:
        st.warning("⚠️ API Token မတွေ့သေးပါ။ Streamlit Secrets ထဲတွင် `FOOTBALL_DATA_TOKEN` ထည့်ထားပါ (သို့မဟုတ်) အပေါ်အကွက်တွင် ရိုက်ထည့်ပါ။")
    elif api_err:
        st.error(f"API ချိတ်ဆက်မှု အခက်အခဲရှိနေပါသည်: {api_err}")

    # ၂။ Upcoming Matches Dropdown (ပွဲစဉ်ရွေးချယ်ခြင်း)
    default_home = "Arsenal"
    default_away = "Chelsea"
    
    if upcoming_matches:
        match_labels = [m["label"] for m in upcoming_matches]
        sel_match_label = st.selectbox("2️⃣ Select Upcoming Match (ကန်မည့် ပွဲစဉ်ရွေးချယ်ပါ)", match_labels)
