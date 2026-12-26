import os
import re
import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

st.set_page_config(page_title="AI Football Predictor (MM Odds)", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Predictor (မြန်မာကြေး & ဂိုးပေါင်း ခွဲခြမ်းစိတ်ဖြာမှု)")

def parse_mm(mm_str):
    s = str(mm_str).strip().replace(" ", "")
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
    return base - (pct * 0.5) if sign == "-" else base + (pct * 0.5)

def format_mm(diff):
    ad = abs(diff)
    b = int(round(ad))
    rem = ad - b
    pct = int(round(abs(rem) * 200))
    if pct < 5:
        return f"{b}="
    return f"{b}-{pct}" if rem < 0 else f"{b}+{pct}"

def eval_mm(mat, fav_side, hdp_str, ou_str):
    hdp = parse_mm(hdp_str)
    ou = parse_mm(ou_str)
    fp, dp, op, up = 0.0, 0.0, 0.0, 0.0
    for i in range(9):
        for j in range(9):
            p = mat[i, j]
            df = (i - j) if fav_side == "Home (အိမ်ကွင်း)" else (j - i)
            mh = df - hdp
            if mh > 0.25:
                fp += p
            elif mh > 0:
                fp += p * 0.75
                dp += p * 0.25
            elif mh == 0:
                fp += p * 0.5
                dp += p * 0.5
            elif mh >= -0.25:
                fp += p * 0.25
                dp += p * 0.75
            else:
                dp += p
            mo = (i + j) - ou
            if mo > 0.25:
                op += p
            elif mo > 0:
                op += p * 0.75
                up += p * 0.25
            elif mo == 0:
                op += p * 0.5
                up += p * 0.5
            elif mo >= -0.25:
                op += p * 0.25
                up += p * 0.75
            else:
                up += p
    return round(fp * 100, 1), round(dp * 100, 1), round(op * 100, 1), round(up * 100, 1)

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
def fetch_data(lcode, token):
    if not token or lcode == "MANUAL":
        return {}, [], ""
    host = "api." + "football-data" + ".org"
    hdr = {"X-Auth-Token": token.strip()}
    stats, matches, warn = {}, [], ""
    try:
        r1 = requests.get(f"https://{host}/v4/competitions/{lcode}/standings", headers=hdr, timeout=10)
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
            warn = "⏳ API Rate Limit (429): ၁ မိနစ်ခန့် စောင့်ပြီးမှ လိဂ်ပြောင်းရွေးပါ။"
    except Exception as e:
        warn = str(e)
    try:
        r2 = requests.get(f"https://{host}/v4/competitions/{lcode}/matches", headers=hdr, params={"status": "SCHEDULED,TIMED"}, timeout=10)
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

def predict_match(hd, ad, w, fav_side, mm_hdp, mm_ou):
    wx = w["xg"]
    ha = hd["gf"] * (1 - wx) + hd["xg"] * wx
    hdb = hd["ga"] * (1 - wx) + hd["xga"] * wx
    aa = ad["gf"] * (1 - wx) + ad["xg"] * wx
    adb = ad["ga"] * (1 - wx) + ad["xga"] * wx
    hfm = 1.0 + ((hd["form"] - 50) / 100.0) * w["form"]
    afm = 1.0 + ((ad["form"] - 50) / 100.0) * w["form"]
    hhm = 1.0 + (hd["h2h"] / 100.0) * w["h2h"]
    ahm = 1.0 - (hd["h2h"] / 100.0) * w["h2h"]
    lg = 1.42
    lh = (ha / lg) * (adb / lg) * lg * w["home"] * hfm * hhm
    la = (aa / lg) * (hdb / lg) * lg * afm * ahm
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
    diff = lh - la
    ai_fav = "Home (အိမ်ကွင်း)" if diff >= 0 else "Away (အဝေးကွင်း)"
    fp, dp, op, up = eval_mm(mat, fav_side, mm_hdp, mm_ou)
    f_idxs = np.argsort(mat.ravel())[::-1][:3]
    scores = [f"{divmod(idx, 9)[0]}-{divmod(idx, 9)[1]}" for idx in f_idxs]
    return {"lh": lh, "la": la, "tot": round(lh + la, 2), "ph": ph, "pd": pd_p, "pa": pa, "ai_fav": ai_fav, "f_mm": format_mm(diff), "f_ou": format_mm(lh + la), "fp": fp, "dp": dp, "op": op, "up": up, "scores": scores}

st.sidebar.header("⚙️ Model Weights")
weights = {
    "xg": st.sidebar.slider("xG Weight", 0.0, 1.0, 0.65, 0.05),
    "form": st.sidebar.slider("Form Impact", 0.0, 0.5, 0.20, 0.05),
    "h2h": st.sidebar.slider("H2H Impact", 0.0, 0.5, 0.15, 0.05),
    "home": st.sidebar.slider("Home Advantage", 1.00, 1.30, 1.12, 0.02)
}

tab1, tab2 = st.tabs(["🎯 မြန်မာကြေး & ပွဲရလဒ် ခန့်မှန်းချက်", "🩺 ပွဲပြီး သုံးသပ်ချက်"])

with tab1:
    c1, c2 = st.columns([2, 1])
    sel_lg = c1.selectbox("1️⃣ လိဂ်ရွေးချယ်ပါ (Select League)", list(LEAGUES.keys()))
    l_code = LEAGUES[sel_lg]
    if l_code != "MANUAL" and not api_token:
        api_token = c2.text_input("API Token", type="password")
    api_teams, up_matches, warn_msg = fetch_data(l_code, api_token)
    if warn_msg:
        st.warning(warn_msg)

    def_h, def_a = "Arsenal", "Chelsea"
    if up_matches:
        labels = [m["label"] for m in up_matches]
        sel_m = st.selectbox("2️⃣ ကန်မည့် ပွဲစဉ်ရွေးချယ်ပါ (Upcoming Match)", labels)
        chosen = next((m for m in up_matches if m["label"] == sel_m), up_matches[0])
        def_h, def_a = chosen["home"], chosen["away"]

    t_list = sorted(list(api_teams.keys()))
    st.divider()

    ch, ca = st.columns(2)
    with ch:
        st.subheader("🏠 အိမ်ကွင်းအသင်း (Home Team)")
        if t_list:
            hi = t_list.index(def_h) if def_h in t_list else 0
            hn = st.selectbox("Home Team", t_list, index=hi, key=f"hs_{l_code}_{def_h}")
            dgf, dga, dfm = api_teams[hn]["gf"], api_teams[hn]["ga"], api_teams[hn]["form"]
        else:
            hn = st.text_input("Home Team", def_h)
            dgf, dga, dfm = 1.80, 1.10, 65
        hgf = st.number_input("သွင်းဂိုးပျမ်းမျှ", 0.0, 5.0, float(dgf), 0.05, key=f"hgf_{hn}")
        hga = st.number_input("ပေးဂိုးပျမ်းမျှ", 0.0, 5.0, float(dga), 0.05, key=f"hga_{hn}")
        hxg = st.number_input("Home xG (Optional)", 0.0, 5.0, float(dgf), 0.05, key=f"hxg_{hn}")
        hxga = st.number_input("Home xGA (Optional)", 0.0, 5.0, float(dga), 0.05, key=f"hxga_{hn}")
        hfm = st.slider("လက်ရှိခြေစွမ်း (Form %)", 0, 100, int(dfm), key=f"hfm_{hn}")
        hh2h = st.slider("H2H အားသာချက် (%)", -50, 50, 0, key=f"hh2h_{hn}")
        hatt = st.checkbox(f"{hn}: တိုက်စစ်မှူး ဒဏ်ရာရ (-15%)", key=f"hatt_{hn}")
        hdef = st.checkbox(f"{hn}: ခံစစ်မှူး ဒဏ်ရာရ (+15% Opp)", key=f"hdef_{hn}")

    with ca:
        st.subheader("✈️ အဝေးကွင်းအသင်း (Away Team)")
        if t_list:
            ai = t_list.index(def_a) if def_a in t_list else min(1, len(t_list) - 1)
            an = st.selectbox("Away Team", t_list, index=ai, key=f"as_{l_code}_{def_a}")
            agf_d, aga_d, afm_d = api_teams[an]["gf"], api_teams[an]["ga"], api_teams[an]["form"]
        else:
            an = st.text_input("Away Team", def_a)
            agf_d, aga_d, afm_d = 1.40, 1.30, 55
        agf = st.number_input("သွင်းဂိုးပျမ်းမျှ", 0.0, 5.0, float(agf_d), 0.05, key=f"agf_{an}")
        aga = st.number_input("ပေးဂိုးပျမ်းမျှ", 0.0, 5.0, float(aga_d), 0.05, key=f"aga_{an}")
        axg = st.number_input("Away xG (Optional)", 0.0, 5.0, float(agf_d), 0.05, key=f"axg_{an}")
        axga = st.number_input("Away xGA (Optional)", 0.0, 5.0, float(aga_d), 0.05, key=f"axga_{an}")
        afm = st.slider("လက်ရှိခြေစွမ်း (Form %)", 0, 100, int(afm_d), key=f"afm_{an}")
        st.info(f"Away H2H အားသာချက်: {-hh2h:+d}%")
        aatt = st.checkbox(f"{an}: တိုက်စစ်မှူး ဒဏ်ရာရ (-15%)", key=f"aatt_{an}")
