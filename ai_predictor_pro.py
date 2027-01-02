import os
import pandas as pd
import streamlit as st
from mm_engine import fetch_league_pack, fetch_h2h_history, run_tipster_model, scan_matches_by_date

st.set_page_config(page_title="AI Football Tipster Pro", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Tipster & High-Probability Match Analyzer")
st.caption("နေ့ရက်အလိုက် နိုင်ခြေအမြင့်ဆုံး ပွဲစဉ်များကို စစ်ထုတ်ပြီး တစ်ပွဲချင်းစီ အသေးစိတ် Data Analysis & မြန်မာကြေး တွက်ချက်စနစ်")

LEAGUES = {
    "Premier League (PL)": "PL", "La Liga (PD)": "PD", "Bundesliga (BL1)": "BL1",
    "Serie A (SA)": "SA", "Ligue 1 (FL1)": "FL1", "Champions League (CL)": "CL",
    "Championship (ELC)": "ELC", "Eredivisie (DED)": "DED", "Primeira Liga (PPL)": "PPL",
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
def cached_league(lcode, token):
    return fetch_league_pack(lcode, token)

@st.cache_data(ttl=3600)
def cached_h2h(mid, hname, aname, token):
    return fetch_h2h_history(mid, hname, aname, token)

def render_venue_and_h2h_tables(hn, an, api_teams, h2h_r, ven_sum):
    st.markdown("#### 📊 ကန်ပြီးသမျှ ပွဲစဉ်များ၏ အိမ်ကွင်း / အဝေးကွင်း ရလဒ်နှင့် ရမှတ်ဇယား")
    h_info, a_info = api_teams.get(hn, {}), api_teams.get(an, {})
    z = {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0}
    h_tot, h_hm, h_aw = h_info.get("TOTAL", z), h_info.get("HOME", z), h_info.get("AWAY", z)
    a_tot, a_hm, a_aw = a_info.get("TOTAL", z), a_info.get("HOME", z), a_info.get("AWAY", z)
    rec_rows = [
        {"အသင်း": f"🏠 {hn}", "အမျိုးအစား": "အိမ်ကွင်း သီးသန့် (Home)", "ပွဲပေါင်း": h_hm["p"], "နိုင်-သရေ-ရှုံး": f"{h_hm['w']}-{h_hm['d']}-{h_hm['l']}", "သွင်းဂိုး စုစုပေါင်း": h_hm["gf"], "ပေးဂိုး စုစုပေါင်း": h_hm["ga"], "ဂိုးကွာခြားချက်": f"{h_hm['gf'] - h_hm['ga']:+d}", "ရမှတ် (Pts)": h_hm["pts"]},
        {"အသင်း": f"🏠 {hn}", "အမျိုးအစား": "အဝေးကွင်း သီးသန့် (Away)", "ပွဲပေါင်း": h_aw["p"], "နိုင်-သရေ-ရှုံး": f"{h_aw['w']}-{h_aw['d']}-{h_aw['l']}", "သွင်းဂိုး စုစုပေါင်း": h_aw["gf"], "ပေးဂိုး စုစုပေါင်း": h_aw["ga"], "ဂိုးကွာခြားချက်": f"{h_aw['gf'] - h_aw['ga']:+d}", "ရမှတ် (Pts)": h_aw["pts"]},
        {"အသင်း": f"🏠 {hn}", "အမျိုးအစား": "စုစုပေါင်း (Total)", "ပွဲပေါင်း": h_tot["p"], "နိုင်-သရေ-ရှုံး": f"{h_tot['w']}-{h_tot['d']}-{h_tot['l']}", "သွင်းဂိုး စုစုပေါင်း": h_tot["gf"], "ပေးဂိုး စုစုပေါင်း": h_tot["ga"], "ဂိုးကွာခြားချက်": f"{h_tot['gf'] - h_tot['ga']:+d}", "ရမှတ် (Pts)": h_tot["pts"]},
        {"အသင်း": f"✈️ {an}", "အမျိုးအစား": "အိမ်ကွင်း သီးသန့် (Home)", "ပွဲပေါင်း": a_hm["p"], "နိုင်-သရေ-ရှုံး": f"{a_hm['w']}-{a_hm['d']}-{a_hm['l']}", "သွင်းဂိုး စုစုပေါင်း": a_hm["gf"], "ပေးဂိုး စုစုပေါင်း": a_hm["ga"], "ဂိုးကွာခြားချက်": f"{a_hm['gf'] - a_hm['ga']:+d}", "ရမှတ် (Pts)": a_hm["pts"]},
        {"အသင်း": f"✈️ {an}", "အမျိုးအစား": "အဝေးကွင်း သီးသန့် (Away)", "ပွဲပေါင်း": a_aw["p"], "နိုင်-သရေ-ရှုံး": f"{a_aw['w']}-{a_aw['d']}-{a_aw['l']}", "သွင်းဂိုး စုစုပေါင်း": a_aw["gf"], "ပေးဂိုး စုစုပေါင်း": a_aw["ga"], "ဂိုးကွာခြားချက်": f"{a_aw['gf'] - a_aw['ga']:+d}", "ရမှတ် (Pts)": a_aw["pts"]},
        {"အသင်း": f"✈️ {an}", "အမျိုးအစား": "စုစုပေါင်း (Total)", "ပွဲပေါင်း": a_tot["p"], "နိုင်-သရေ-ရှုံး": f"{a_tot['w']}-{a_tot['d']}-{a_tot['l']}", "သွင်းဂိုး စုစုပေါင်း": a_tot["gf"], "ပေးဂိုး စုစုပေါင်း": a_tot["ga"], "ဂိုးကွာခြားချက်": f"{a_tot['gf'] - a_tot['ga']:+d}", "ရမှတ် (Pts)": a_tot["pts"]}
    ]
    st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)
    if h2h_r:
        st.markdown(f"#### 📜 ထိပ်တိုက်တွေ့ဆုံမှု ရလဒ်များ (အိမ်ကွင်း / အဝေးကွင်း ခွဲခြားချက်): {hn} vs {an}")
        hc1, hc2 = st.columns(2)
        hc1.info(f"🏠 **{hn} အိမ်ကွင်းတွင် တွေ့ဆုံမှု:** {hn} နိုင် **{ven_sum.get('h_home_w', 0)}** ပွဲ • သရေ **{ven_sum.get('h_home_d', 0)}** ပွဲ • {an} နိုင် **{ven_sum.get('h_home_l', 0)}** ပွဲ")
        hc2.info(f"✈️ **{an} အိမ်ကွင်းတွင် တွေ့ဆုံမှု:** {hn} နိုင် **{ven_sum.get('h_away_w', 0)}** ပွဲ • သရေ **{ven_sum.get('h_away_d', 0)}** ပွဲ • {an} နိုင် **{ven_sum.get('h_away_l', 0)}** ပွဲ")
        st.dataframe(pd.DataFrame(h2h_r), use_container_width=True, hide_index=True)

st.sidebar.header("⚙️ Model Feature Weights")
weights = {
    "xg": st.sidebar.slider("xG Weight (vs Actual Goals)", 0.0, 1.0, 0.65, 0.05),
    "form": st.sidebar.slider("Recent Form Weight", 0.0, 0.5, 0.20, 0.05),
    "h2h": st.sidebar.slider("Head-to-Head Weight", 0.0, 0.5, 0.15, 0.05),
    "home": st.sidebar.slider("Home Advantage", 1.00, 1.30, 1.12, 0.02)
}

c_top1, c_top2 = st.columns([2, 1])
sel_lg = c_top1.selectbox("🏆 လိဂ်ရွေးချယ်ပါ (Select League)", list(LEAGUES.keys()))
l_code = LEAGUES[sel_lg]
if l_code != "MANUAL" and not api_token:
    api_token = c_top2.text_input("API Token", type="password")

api_teams, up_matches, warn_msg = cached_league(l_code, api_token)
if warn_msg:
    st.warning(warn_msg)

st.subheader("1️⃣ နေ့ရက်အလိုက် နိုင်ခြေအမြင့်ဆုံး ပွဲစဉ်များ စစ်ထုတ်ရန်")
high_prob_matches = []

if up_matches:
    avail_dates = sorted(list(set(m["date"] for m in up_matches)))
    f1, f2 = st.columns([1, 2])
    sel_date = f1.selectbox("📆 နေ့ရက် ရွေးချယ်ပါ (MMT)", ["ALL (ရက်စွဲအားလုံး)"] + avail_dates)
    min_prob = f2.slider("🎯 အနည်းဆုံး အနိုင်ရနိုင်ခြေ ရာခိုင်နှုန်း သတ်မှတ်ရန် (Win Probability %)", 40, 85, 55, 5)
    date_filter = "ALL" if sel_date.startswith("ALL") else sel_date

    high_prob_matches = scan_matches_by_date(up_matches, api_teams, weights, date_filter, float(min_prob))

    if high_prob_matches:
        st.success(f"ရွေးချယ်ထားသော နေ့ရက်အတွက် နိုင်ခြေ **{min_prob}% နှင့်အထက်** ရှိသော ပွဲစဉ် **{len(high_prob_matches)}** ပွဲ တွေ့ရှိပါသည်။")
        df_rank = pd.DataFrame(high_prob_matches)
        cols = ["ရက်စွဲ (MMT)", "အချိန်", "ပွဲစဉ်", "နိုင်ခြေအမြင့်ဆုံးအသင်း", "အနိုင်ရနိုင်ခြေ (%)", "AI ခန့်မှန်းကြေး", "ဂိုးပေါ်/အောက်", "AI အသေချာဆုံး ရွေးချယ်မှု"]
        st.dataframe(
            df_rank[cols],
            use_container_width=True,
            hide_index=True,
            column_config={"အနိုင်ရနိုင်ခြေ (%)": st.column_config.ProgressColumn("အနိုင်ရနိုင်ခြေ (%)", format="%.1f%%", min_value=0, max_value=100)}
        )
    else:
        st.warning(f"ရွေးချယ်ထားသော နေ့ရက်တွင် နိုင်ခြေ {min_prob}% နှင့်အထက် ပွဲစဉ် မရှိပါ။ အပေါ်ရှိ Slider ကို လျှော့ချ၍ ကြည့်ရှုနိုင်ပါသည်။")
else:
    st.info("API မှ ပွဲစဉ်ဇယား မရရှိသေးပါ (သို့မဟုတ်) Manual Input ကို ရွေးချယ်ထားပါသည်။")

st.divider()
st.subheader("2️⃣ ရွေးထုတ်ထားသော ပွဲစဉ်များထဲမှ တစ်ပွဲချင်းစီ အသေးစိတ် Data Analysis ပြုလုပ်ရန်")

def_h, def_a, match_id = "Arsenal", "Chelsea", None
if high_prob_matches:
    hp_labels = [r["label"] for r in high_prob_matches]
    sel_hp = st.selectbox("🎯 Data Analysis ပြုလုပ်မည့် နိုင်ခြေအမြင့်ဆုံး ပွဲစဉ်ကို ရွေးချယ်ပါ", hp_labels)
    chosen = next((m for m in up_matches if m["label"] == sel_hp), None)
    if chosen:
        def_h, def_a, match_id = chosen["home"], chosen["away"], chosen["id"]
elif up_matches:
    all_labels = [m["label"] for m in up_matches]
    sel_hp = st.selectbox("🎯 Data Analysis ပြုလုပ်မည့် ပွဲစဉ်ကို ရွေးချယ်ပါ", all_labels)
    chosen = next((m for m in up_matches if m["label"] == sel_hp), None)
    if chosen:
        def_h, def_a, match_id = chosen["home"], chosen["away"], chosen["id"]

t_list = sorted(list(api_teams.keys()))
ch, ca = st.columns(2)
with ch:
    st.markdown("#### 🏠 အိမ်ကွင်းအသင်း (Home Team)")
    if t_list:
        hn = st.selectbox("Home Team", t_list, index=t_list.index(def_h) if def_h in t_list else 0, key=f"hs_{l_code}_{def_h}")
        h_hm_rec = api_teams[hn].get("HOME", {})
        dgf = round(h_hm_rec["gf"] / h_hm_rec["p"], 2) if h_hm_rec.get("p", 0) > 0 else api_teams[hn]["gf"]
        dga = round(h_hm_rec["ga"] / h_hm_rec["p"], 2) if h_hm_rec.get("p", 0) > 0 else api_teams[hn]["ga"]
        dfm = api_teams[hn]["form"]
    else:
        hn = st.text_input("Home Team", def_h)
        dgf, dga, dfm = 1.80, 1.10, 65
    hgf = st.number_input("အိမ်ကွင်း သွင်းဂိုးပျမ်းမျှ", 0.0, 5.0, float(dgf), 0.05, key=f"hgf_{hn}")
    hga = st.number_input("အိမ်ကွင်း ပေးဂိုးပျမ်းမျှ", 0.0, 5.0, float(dga), 0.05, key=f"hga_{hn}")
    hxg = st.number_input("Home xG (Optional)", 0.0, 5.0, float(dgf), 0.05, key=f"hxg_{hn}")
    hxga = st.number_input("Home xGA (Optional)", 0.0, 5.0, float(dga), 0.05, key=f"hxga_{hn}")
    hfm = st.slider("လက်ရှိခြေစွမ်း (Form %)", 0, 100, int(dfm), key=f"hfm_{hn}")

with ca:
    st.markdown("#### ✈️ အဝေးကွင်းအသင်း (Away Team)")
    if t_list:
        an = st.selectbox("Away Team", t_list, index=t_list.index(def_a) if def_a in t_list else min(1, len(t_list) - 1), key=f"as_{l_code}_{def_a}")
        a_aw_rec = api_teams[an].get("AWAY", {})
        agf_d = round(a_aw_rec["gf"] / a_aw_rec["p"], 2) if a_aw_rec.get("p", 0) > 0 else api_teams[an]["gf"]
        aga_d = round(a_aw_rec["ga"] / a_aw_rec["p"], 2) if a_aw_rec.get("p", 0) > 0 else api_teams[an]["ga"]
        afm_d = api_teams[an]["form"]
    else:
        an = st.text_input("Away Team", def_a)
        agf_d, aga_d, afm_d = 1.40, 1.30, 55
    agf = st.number_input("အဝေးကွင်း သွင်းဂိုးပျမ်းမျှ", 0.0, 5.0, float(agf_d), 0.05, key=f"agf_{an}")
    aga = st.number_input("အဝေးကွင်း ပေးဂိုးပျမ်းမျှ", 0.0, 5.0, float(aga_d), 0.05, key=f"aga_{an}")
    axg = st.number_input("Away xG (Optional)", 0.0, 5.0, float(agf_d), 0.05, key=f"axg_{an}")
    axga = st.number_input("Away xGA (Optional)", 0.0, 5.0, float(aga_d), 0.05, key=f"axga_{an}")
    afm = st.slider("လက်ရှိခြေစွမ်း (Form %)", 0, 100, int(afm_d), key=f"afm_{an}")

h2h_recs, auto_h2h_edge, avg_h2h_g, ven_summary = cached_h2h(match_id, hn, an, api_token)
