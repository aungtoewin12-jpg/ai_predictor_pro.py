import os
import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

st.set_page_config(page_title="AI Football Predictor Pro", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Predictor & Diagnosis System")
st.caption("1. Dixon-Coles Goal Modeling • 2. Feature Engineering • 3. Odds Anomaly Detection • 4. Post-Match Diagnosis")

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
    "Manual Input": "MANUAL"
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
            warn = "API Rate Limit (429): Please wait 1 minute before switching leagues."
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

def run_model(hd, ad, w, mkt):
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
    o25 = sum(mat[i, j] for i in range(9) for j in range(9) if i + j > 2.5) * 100
    btts = sum(mat[i, j] for i in range(9) for j in range(9) if i > 0 and j > 0) * 100
    f_idxs = np.argsort(mat.ravel())[::-1][:3]
    scores = [f"{divmod(idx, 9)[0]}-{divmod(idx, 9)[1]} ({mat[divmod(idx, 9)]*100:.1f}%)" for idx in f_idxs]
    sp = ph if mkt["side"] == "Home Win" else (pd_p if mkt["side"] == "Draw" else pa)
    o_imp = (1.0 / mkt["open"]) * 100
    c_imp = (1.0 / mkt["curr"]) * 100
    sh = c_imp - o_imp
    ed = sp - c_imp
    if ed >= 5.0 and sh >= 3.5:
        st_txt = "🔥 TOP PICK: Sharp Money + AI Value"
    elif sh >= 6.0 and ed < 0:
        st_txt = "⚠️ STEAM TRAP: Market Drop but No AI Value"
    elif ed >= 5.0:
        st_txt = "✅ VALUE BET: Positive Expected Value (+EV)"
    elif sh >= 5.0:
        st_txt = "⚡ STEAM MOVE: Unusual Market Drop"
    elif ed <= -5.0:
        st_txt = "❌ OVERVALUED: Avoid"
    else:
        st_txt = "⚖️ FAIR MARKET"
    return {"lh": lh, "la": la, "ph": ph, "pd": pd_p, "pa": pa, "o25": o25, "btts": btts, "ah": lh - la, "scores": scores, "mat": mat, "sp": sp, "f_odds": round(100.0 / max(sp, 1.0), 2), "c_imp": c_imp, "sh": sh, "ed": ed, "status": st_txt}

st.sidebar.header("⚙️ Model Feature Weights")
w_xg = st.sidebar.slider("xG Weight", 0.0, 1.0, 0.65, 0.05)
w_form = st.sidebar.slider("Recent Form Impact", 0.0, 0.5, 0.20, 0.05)
w_h2h = st.sidebar.slider("H2H Impact", 0.0, 0.5, 0.15, 0.05)
w_home = st.sidebar.slider("Home Advantage", 1.00, 1.30, 1.12, 0.02)
weights = {"xg": w_xg, "form": w_form, "h2h": w_h2h, "home": w_home}

tab1, tab2 = st.tabs(["🎯 1-3. AI Match Predictor", "🩺 4. Post-Match Diagnosis"])

with tab1:
    c1, c2 = st.columns([2, 1])
    sel_lg = c1.selectbox("1️⃣ Select League", list(LEAGUES.keys()))
    l_code = LEAGUES[sel_lg]
    if l_code != "MANUAL" and not api_token:
        api_token = c2.text_input("API Token", type="password")
    api_teams, up_matches, warn_msg = fetch_league_data(l_code, api_token)
    if warn_msg:
        st.warning(warn_msg)
    def_h, def_a = "Arsenal", "Chelsea"
    if up_matches:
        labels = [m["label"] for m in up_matches]
        sel_m = st.selectbox("2️⃣ Select Upcoming Match", labels)
        chosen = next((m for m in up_matches if m["label"] == sel_m), up_matches[0])
        def_h, def_a = chosen["home"], chosen["away"]
    t_list = sorted(list(api_teams.keys()))
    st.divider()
    ch, ca = st.columns(2)
    with ch:
        st.subheader("🏠 Home Team")
        if t_list:
            hi = t_list.index(def_h) if def_h in t_list else 0
            hn = st.selectbox("Home Team", t_list, index=hi, key=f"hs_{l_code}_{def_h}")
            dgf, dga, dfm = api_teams[hn]["gf"], api_teams[hn]["ga"], api_teams[hn]["form"]
        else:
            hn = st.text_input("Home Team", def_h)
            dgf, dga, dfm = 1.80, 1.10, 65
        hgf = st.number_input("Home Avg Goals For", 0.0, 5.0, float(dgf), 0.05, key=f"hgf_{hn}")
        hga = st.number_input("Home Avg Goals Against", 0.0, 5.0, float(dga), 0.05, key=f"hga_{hn}")
        hxg = st.number_input("Home Avg xG", 0.0, 5.0, float(dgf), 0.05, key=f"hxg_{hn}")
        hxga = st.number_input("Home Avg xGA", 0.0, 5.0, float(dga), 0.05, key=f"hxga_{hn}")
        hfm = st.slider("Home Form (0-100%)", 0, 100, int(dfm), key=f"hfm_{hn}")
        hh2h = st.slider("Home H2H Edge (%)", -50, 50, 0, key=f"hh2h_{hn}")
        hatt = st.checkbox(f"{hn}: Key Attacker Out (-15%)", key=f"hatt_{hn}")
        hdef = st.checkbox(f"{hn}: Key Defender Out (+15% Opp)", key=f"hdef_{hn}")
    with ca:
        st.subheader("✈️ Away Team")
        if t_list:
            ai = t_list.index(def_a) if def_a in t_list else min(1, len(t_list) - 1)
            an = st.selectbox("Away Team", t_list, index=ai, key=f"as_{l_code}_{def_a}")
            agf_d, aga_d, afm_d = api_teams[an]["gf"], api_teams[an]["ga"], api_teams[an]["form"]
        else:
            an = st.text_input("Away Team", def_a)
            agf_d, aga_d, afm_d = 1.40, 1.30, 55
        agf = st.number_input("Away Avg Goals For", 0.0, 5.0, float(agf_d), 0.05, key=f"agf_{an}")
        aga = st.number_input("Away Avg Goals Against", 0.0, 5.0, float(aga_d), 0.05, key=f"aga_{an}")
        axg = st.number_input("Away Avg xG", 0.0, 5.0, float(agf_d), 0.05, key=f"axg_{an}")
        axga = st.number_input("Away Avg xGA", 0.0, 5.0, float(aga_d), 0.05, key=f"axga_{an}")
        afm = st.slider("Away Form (0-100%)", 0, 100, int(afm_d), key=f"afm_{an}")
        st.info(f"Away H2H Edge: {-hh2h:+d}%")
        aatt = st.checkbox(f"{an}: Key Attacker Out (-15%)", key=f"aatt_{an}")
        adef = st.checkbox(f"{an}: Key Defender Out (+15% Opp)", key=f"adef_{an}")
    st.divider()
    st.subheader("📈 3. Odds Movement & Anomaly Detection")
    mc1, mc2, mc3 = st.columns(3)
    tside = mc1.selectbox("Outcome", ["Home Win", "Draw", "Away Win"])
    oop = mc2.number_input("Opening Odds", 1.01, 30.0, 1.95, 0.01)
    cop = mc3.number_input("Current Odds", 1.01, 30.0, 1.80, 0.01)
    res = run_model({"gf": hgf, "ga": hga, "xg": hxg, "xga": hxga, "form": hfm, "h2h": hh2h, "att_out": hatt, "def_out": hdef}, {"gf": agf, "ga": aga, "xg": axg, "xga": axga, "form": afm, "att_out": aatt, "def_out": adef}, weights, {"side": tside, "open": oop, "curr": cop})
    st.divider()
    st.subheader(f"🤖 AI Prediction: {hn} vs {an}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Projected xG", f"{res['lh']:.2f} - {res['la']:.2f}")
    k2.metric("1X2 Probabilities", f"{res['ph']:.1f}% | {res['pd']:.1f}% | {res['pa']:.1f}%")
