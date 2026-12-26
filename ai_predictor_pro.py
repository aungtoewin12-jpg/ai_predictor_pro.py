import os
import re
import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

# =====================================================================
# PAGE CONFIG & HEADER
# =====================================================================
st.set_page_config(page_title="AI Football Predictor (MM Odds Edition)", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Predictor (မြန်မာကြေး & ဂိုးပေါင်း ခွဲခြမ်းစိတ်ဖြာမှု)")
st.caption("Dixon-Coles Goal Model • မြန်မာကြေး နှိုင်းယှဉ်ချက် • အိမ်ကွင်း/အဝေးကွင်း အနိုင်အရှုံး & ဂိုးပေါ်/ဂိုးအောက်")

# =====================================================================
# MYANMAR ODDS PARSER & EVALUATOR (မြန်မာကြေး တွက်ချက်စနစ်)
# =====================================================================
def parse_mm_odds(mm_str):
    """
    မြန်မာကြေး (ဥပမာ '1-50', '2+30', '0=50', '1=', '2') ကို ဂိုးကွာဟချက် (Goal Line) အဖြစ် ပြောင်းလဲခြင်း
    - (အရှုံးပေး) = အပေါ်ကြေးအသင်းက အနိုင်ရပြီး ကြေးပေးရမည်
    + (အနိုင်ပေး) = အပေါ်ကြေးအသင်းက ဂိုးပြတ်မှ အပြည့်စားရမည်
    """
    s = str(mm_str).strip().replace(" ", "")
    if not s:
        return 0.0
    m = re.match(r"^(\d+)([+\-=])(\d*)$", s)
    if not m:
        try:
            return float(s)
        except Exception:
            return 0.0
    base = float(m.group(1))
    sign = m.group(2)
    pct = float(m.group(3)) / 100.0 if m.group(3) else 0.0
    if sign == "=":
        return base
    elif sign == "-":
        return base - (pct * 0.5)
    else:
        return base + (pct * 0.5)

def format_fair_mm(goal_diff):
    """AI တွက်ချက်မှုမှ ထွက်လာသော Fair Goal Difference ကို မြန်မာကြေး ပုံစံပြောင်းပြခြင်း"""
    abs_d = abs(goal_diff)
    base = int(round(abs_d))
    rem = abs_d - base
    pct = int(round(abs(rem) * 200))
    if pct < 5:
        return f"{base}="
    elif rem < 0:
        return f"{base}-{pct}"
    else:
        return f"{base}+{pct}"

def evaluate_mm_handicap(matrix, fav_side, mm_line_str):
    """မြန်မာကြေးအရ အပေါ်ကြေး (Fav) နှင့် အောက်ကြေး (Dog) နိုင်ခြေ တွက်ချက်ခြင်း"""
    line = parse_mm_odds(mm_line_str)
    fav_win_p = 0.0
    dog_win_p = 0.0
    for i in range(9):
        for j in range(9):
            p = matrix[i, j]
            diff = (i - j) if fav_side == "Home (အိမ်ကွင်း)" else (j - i)
            margin = diff - line
            if margin > 0.25:
                fav_win_p += p
            elif margin > 0:
                fav_win_p += p * 0.75
                dog_win_p += p * 0.25
            elif margin == 0:
                fav_win_p += p * 0.5
                dog_win_p += p * 0.5
            elif margin >= -0.25:
                fav_win_p += p * 0.25
                dog_win_p += p * 0.75
            else:
                dog_win_p += p
    return round(fav_win_p * 100, 1), round(dog_win_p * 100, 1), line

def evaluate_mm_ou(matrix, ou_line_str):
    """မြန်မာ ဂိုးပေါင်းကြေး (ဥပမာ 3-50, 2+80) အရ ဂိုးပေါ် (Over) နှင့် ဂိုးအောက် (Under) တွက်ချက်ခြင်း"""
    line = parse_mm_odds(ou_line_str)
    over_p = 0.0
    under_p = 0.0
    for i in range(9):
        for j in range(9):
            p = matrix[i, j]
            total = i + j
            margin = total - line
            if margin > 0.25:
                over_p += p
            elif margin > 0:
                over_p += p * 0.75
                under_p += p * 0.25
            elif margin == 0:
                over_p += p * 0.5
                under_p += p * 0.5
            elif margin >= -0.25:
                over_p += p * 0.25
                under_p += p * 0.75
            else:
                under_p += p
    return round(over_p * 100, 1), round(under_p * 100, 1), line

# =====================================================================
# API DATA FETCHER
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

@st.cache_data(ttl=3600)
def fetch_league_data(league_code, token):
    if not token or league_code == "MANUAL":
        return {}, [], ""
    host = "api." + "football-data" + ".org"
    st_url = f"https://{host}/v4/competitions/{league_code.strip()}/standings"
    mt_url = f"https://{host}/v4/competitions/{league_code.strip()}/matches"
    headers = {"X-Auth-Token": token.strip()}
    stats, matches, warn = {}, [], ""
    try:
        r1 = requests.get(st_url, headers=headers, timeout=10)
        if r1.status_code == 200:
            for g in r1.json().get("standings", []):
                if g.get("type") == "TOTAL":
                    for row in g.get("table", []):
                        nm = row["team"]["name"]
                        pl = max(row.get("playedGames", 1), 1)
                        fm = (row.get("form", "") or "").replace(",", "")
                        pts = sum(3 if c == "W" else (1 if c == "D" else 0) for c in fm)
                        rt = round((pts / max(len(fm) * 3, 1)) * 100) if fm else 50
                        stats[nm] = {"gf": round(row.get("goalsFor", 0) / pl, 2), "ga": round(row.get("goalsAgainst", 0) / pl, 2), "form": rt}
        elif r1.status_code == 429:
            warn = "⏳ API Rate Limit ပြည့်သွားပါသဖြင့် ၁ မိနစ်ခန့် စောင့်ပြီးမှ လိဂ်ပြောင်းရွေးပါ။"
    except Exception as e:
        warn = str(e)
    try:
        r2 = requests.get(mt_url, headers=headers, params={"status": "SCHEDULED,TIMED"}, timeout=10)
        if r2.status_code == 200:
            for m in r2.json().get("matches", [])[:25]:
                dt = m.get("utcDate", "")[:16].replace("T", " ")
                ht, at = m["homeTeam"]["name"], m["awayTeam"]["name"]
                matches.append({"label": f"[{dt} UTC] {ht} vs {at}", "home": ht, "away": at})
                if ht not in stats:
                    stats[ht] = {"gf": 1.45, "ga": 1.35, "form": 50}
                if at not in stats:
                    stats[at] = {"gf": 1.35, "ga": 1.45, "form": 50}
    except Exception:
        pass
    return stats, matches, warn

def dc_rho(x, y, lx, ly, rho=-0.13):
    if x == 0 and y == 0:
        return 1 - (lx * ly * rho)
    if x == 0 and y == 1:
        return 1 + (lx * rho)
    if x == 1 and y == 0:
        return 1 + (ly * rho)
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0

def run_mm_model(hd, ad, w, fav_side, mm_hdp, mm_ou):
    w_xg = w["xg"]
    ha = hd["gf"] * (1 - w_xg) + hd["xg"] * w_xg
    hd_b = hd["ga"] * (1 - w_xg) + hd["xga"] * w_xg
    aa = ad["gf"] * (1 - w_xg) + ad["xg"] * w_xg
    ad_b = ad["ga"] * (1 - w_xg) + ad["xga"] * w_xg
    hf_m = 1.0 + ((hd["form"] - 50) / 100.0) * w["form"]
    af_m = 1.0 + ((ad["form"] - 50) / 100.0) * w["form"]
    hh_m = 1.0 + (hd["h2h"] / 100.0) * w["h2h"]
    ah_m = 1.0 - (hd["h2h"] / 100.0) * w["h2h"]
    lg = 1.42
    lh = (ha / lg) * (ad_b / lg) * lg * w["home"] * hf_m * hh_m
    la = (aa / lg) * (hd_b / lg) * lg * af_m * ah_m
    if hd["att_out"]:
        lh *= 0.85
    if hd["def_out"]:
        la *= 1.15
    if ad["att_out"]:
        la *= 0.85
    if ad["def_out"]:
        lh *= 1.15
    lh, la = max(lh, 0.15), max(la, 0.15)
    mat = np.zeros((9, 9))
    for i in range(9):
        for j in range(9):
            mat[i, j] = poisson.pmf(i, lh) * poisson.pmf(j, la) * dc_rho(i, j, lh, la)
    mat /= np.sum(mat)

    ph = np.sum(np.tril(mat, -1)) * 100
    pd_p = np.sum(np.diag(mat)) * 100
    pa = np.sum(np.triu(mat, 1)) * 100

    # Fair AI Line vs Bookie MM Line
    goal_diff = lh - la
    ai_fav = "Home (အိမ်ကွင်း)" if goal_diff >= 0 else "Away (အဝေးကွင်း)"
    fair_mm_str = format_fair_mm(goal_diff)
    fair_ou_str = format_fair_mm(lh + la)

    fav_p, dog_p, bookie_hdp_val = evaluate_mm_handicap(mat, fav_side, mm_hdp)
    over_p, under_p, bookie_ou_val = evaluate_mm_ou(mat, mm_ou)

    f_idxs = np.argsort(mat.ravel())[::-1][:3]
    scores = [f"{divmod(idx, 9)[0]}-{divmod(idx, 9)[1]}" for idx in f_idxs]

    return {
        "lh": lh, "la": la, "total_g": round(lh + la, 2),
        "ph": ph, "pd": pd_p, "pa": pa,
        "ai_fav": ai_fav, "fair_mm": fair_mm_str, "fair_ou": fair_ou_str,
        "fav_p": fav_p, "dog_p": dog_p,
        "over_p": over_p, "under_p": under_p,
        "scores": scores, "mat": mat
    }

# =====================================================================
# SIDEBAR & MAIN TABS
# =====================================================================
st.sidebar.header("⚙️ Model Feature Weights")
w_xg = st.sidebar.slider("xG Weight", 0.0, 1.0, 0.65, 0.05)
w_form = st.sidebar.slider("Recent Form Impact", 0.0, 0.5, 0.20, 0.05)
w_h2h = st.sidebar.slider("H2H Impact", 0.0, 0.5, 0.15, 0.05)
w_home = st.sidebar.slider("Home Advantage", 1.00, 1.30, 1.12, 0.02)
weights = {"xg": w_xg, "form": w_form, "h2h": w_h2h, "home": w_home}

tab1, tab2 = st.tabs(["🎯 မြန်မာကြေး & ပွဲရလဒ် ခန့်မှန်းချက်", "🩺 ပွဲပြီး သုံးသပ်ချက် (Diagnosis)"])

with tab1:
    c1, c2 = st.columns([2, 1])
    sel_lg = c1.selectbox("1️⃣ လိဂ်ရွေးချယ်ပါ (Select League)", list(LEAGUES.keys()))
    l_code = LEAGUES[sel_lg]
    if l_code != "MANUAL" and not api_token:
        api_token = c2.text_input("API Token", type="password")
    api_teams, up_matches, warn_msg = fetch_league_data(l_code, api_token)
    if warn_msg:
        st.warning(warn_msg)

    def_h, def_a = "Arsenal", "Chelsea"
    if up_matches:
        labels = [m["label"] for m in up_matches]
        sel_m = st.selectbox("2️⃣ ကန်မည့် ပွဲစဉ်ရွေးချယ်ပါ (Upcoming Match)", labels)
        chosen = next((m for m in up_matches if m["label"] == sel_m), up_matches[0])
