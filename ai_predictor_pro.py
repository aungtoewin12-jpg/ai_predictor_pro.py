import os
import pandas as pd
import streamlit as st
from mm_engine import fetch_api_data, run_prediction

st.set_page_config(page_title="AI Football Predictor (MM Odds)", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Predictor (မြန်မာကြေး & ဂိုးပေါင်း ခွဲခြမ်းစိတ်ဖြာမှု)")

LEAGUES = {
    "Premier League (PL)": "PL", "La Liga (PD)": "PD", "Bundesliga (BL1)": "BL1",
    "Serie A (SA)": "SA", "Ligue 1 (FL1)": "FL1", "Champions League (CL)": "CL",
    "Championship (ELC)": "ELC", "Eredivisie (DED)": "DED", "Primeira Liga (PPL)": "PPL",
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
def cached_fetch(lcode, token):
    return fetch_api_data(lcode, token)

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
    api_teams, up_matches, warn_msg = cached_fetch(l_code, api_token)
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
            hn = st.selectbox("Home Team", t_list, index=t_list.index(def_h) if def_h in t_list else 0, key=f"hs_{l_code}_{def_h}")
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
            an = st.selectbox("Away Team", t_list, index=t_list.index(def_a) if def_a in t_list else min(1, len(t_list) - 1), key=f"as_{l_code}_{def_a}")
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
        adef = st.checkbox(f"{an}: ခံစစ်မှူး ဒဏ်ရာရ (+15% Opp)", key=f"adef_{an}")

    st.divider()
    st.subheader("🇲🇲 မြန်မာကြေး (Myanmar Body & Goal Total) ထည့်သွင်းပါ")
    mc1, mc2, mc3 = st.columns(3)
    fav_side = mc1.selectbox("အပေါ်ကြေးပေးထားသည့် အသင်း", ["Home (အိမ်ကွင်း)", "Away (အဝေးကွင်း)"])
    mm_hdp = mc2.text_input("ဘော်ဒီကြေး (ဥပမာ 1-50, 0=50, 2+30)", "1-50")
    mm_ou = mc3.text_input("ဂိုးပေါင်းကြေး (ဥပမာ 3-50, 2+80, 3=)", "3-50")

    res = run_prediction(
        {"gf": hgf, "ga": hga, "xg": hxg, "xga": hxga, "form": hfm, "h2h": hh2h, "att": hatt, "def": hdef},
        {"gf": agf, "ga": aga, "xg": axg, "xga": axga, "form": afm, "att": aatt, "def": adef},
        weights, fav_side, mm_hdp, mm_ou
    )

    st.divider()
    st.subheader(f"🏆 AI ခန့်မှန်းချက် ရလဒ်: {hn} vs {an}")

    if res["ph"] > res["pa"] + 8:
        win_v = f"🏠 အိမ်ကွင်း ({hn}) အနိုင်ရရန် အခြေအနေကောင်း"
    elif res["pa"] > res["ph"] + 8:
        win_v = f"✈️ အဝေးကွင်း ({an}) အနိုင်ရရန် အခြေအနေကောင်း"
    else:
        win_v = "🤝 သရေကျရန် သို့မဟုတ် အကြိတ်အနယ် ဖြစ်မည့်ပွဲ"

    fav_nm = hn if "Home" in fav_side else an
    dog_nm = an if "Home" in fav_side else hn

    if res["fp"] >= 54:
        b_pick = f"🔥 အပေါ်ကြေး ({fav_nm} {mm_hdp}) ရွေးချယ်သင့်သည်"
    elif res["dp"] >= 54:
        b_pick = f"🔥 အောက်ကြေး ({dog_nm} +{mm_hdp}) ရွေးချယ်သင့်သည်"
    else:
        b_pick = f"⚖️ ကြေးမှန်နေသည် (အပေါ် {res['fp']}% vs အောက် {res['dp']}%)"

    if res["op"] >= 54:
        o_pick = f"⬆️ ဂိုးပေါ် (Goal Over {mm_ou}) အားသာသည်"
    elif res["up"] >= 54:
        o_pick = f"⬇️ ဂိုးအောက် (Goal Under {mm_ou}) အားသာသည်"
    else:
        o_pick = f"⚖️ ဂိုးပေါ်/ဂိုးအောက် မျှခြေ (ပေါ် {res['op']}% vs အောက် {res['up']}%)"

    r1, r2 = st.columns(2)
    r1.success(f"### ⚽ အနိုင်/အရှုံး ခန့်မှန်းချက်\n**{win_v}**\n\n* အိမ်ကွင်းနိုင်ခြေ: **{res['ph']:.1f}%** | သရေ: **{res['pd']:.1f}%** | အဝေးကွင်းနိုင်ခြေ: **{res['pa']:.1f}%**\n* ဖြစ်နိုင်ခြေ အများဆုံး ဂိုးရလဒ်: **{', '.join(res['scores'])}**")
    r2.info(f"### 📊 ဂိုးပေါ် / ဂိုးအောက် (Goal Over/Under)\n**{o_pick}**\n\n* AI ခန့်မှန်း စုစုပေါင်းသွင်းဂိုး: **{res['tot']} ဂိုး**\n* ဂိုးပေါ် (Over) နိုင်ခြေ: **{res['op']}%** | ဂိုးအောက် (Under) နိုင်ခြေ: **{res['up']}%**")

    st.markdown("### 🇲🇲 မြန်မာကြေး နှင့် AI ကြေး နှိုင်းယှဉ်ချက် ဇယား")
    st.table(pd.DataFrame([
        {
            "အမျိုးအစား": "ဘော်ဒီကြေး (Handicap)",
            "ဖွင့်လှစ်ထားသည့် မြန်မာကြေး": f"{fav_nm} ({mm_hdp})",
            "AI တွက်ချက်မှု (Fair Line)": f"{res['ai_fav'].split()[0]} ({res['f_mm']})",
            "AI ရွေးချယ်မှု အကြံပြုချက်": b_pick
        },
        {
            "အမျိုးအစား": "ဂိုးပေါင်းကြေး (Goal O/U)",
            "ဖွင့်လှစ်ထားသည့် မြန်မာကြေး": f"ဂိုးပေါင်း ({mm_ou})",
            "AI တွက်ချက်မှု (Fair Line)": f"ဂိုးပေါင်း ({res['f_ou']})",
            "AI ရွေးချယ်မှု အကြံပြုချက်": o_pick
        }
    ]))

with tab2:
    st.header("🩺 ပွဲပြီး သုံးသပ်ချက် (Post-Match Diagnosis)")
    dc1, dc2 = st.columns(2)
    pxh = dc1.number_input("AI ခန့်မှန်း အိမ်ရှင်ဂိုး", 0.0, 6.0, round(res["lh"], 2), 0.05)
    pxa = dc1.number_input("AI ခန့်မှန်း ဧည့်သည်ဂိုး", 0.0, 6.0, round(res["la"], 2), 0.05)
    agh = dc2.number_input("တကယ်သွင်းခဲ့သည့် အိမ်ရှင်ဂိုး", 0, 15, 1, 1)
    aga_m = dc2.number_input("တကယ်သွင်းခဲ့သည့် ဧည့်သည်ဂိုး", 0, 15, 2, 1)
    rc = st.selectbox("ပွဲအတွင်း ထူးခြားဖြစ်ရပ်", ["ပုံမှန်အတိုင်း ပြီးဆုံး", "အိမ်ရှင် အနီကတ်ထိ", "ဧည့်သည် အနီကတ်ထိ", "စောစီးစွာ ပင်နယ်တီ/ကိုယ့်ဂိုးကိုယ်သွင်း"])
    if st.button("🔎 ပြန်လည်သုံးသပ်မည်", type="primary"):
        if rc != "ပုံမှန်အတိုင်း ပြီးဆုံး":
            st.warning(f"မမျှော်လင့်သော ဖြစ်ရပ် ({rc}) ကြောင့် ရလဒ်ပြောင်းလဲခြင်း ဖြစ်ပါသည်။ မော်ဒယ်ကို ပြင်ရန် မလိုပါ။")
        elif abs((pxh - pxa) - (agh - aga_m)) > 1.5:
            st.error("ဂိုးကွာဟချက် များနေပါသဖြင့် ဘယ်ဘက် Sidebar ရှိ Form သို့မဟုတ် H2H အလေးချိန်ကို ချိန်ညှိကြည့်ပါ။")
        else:
            st.success("✅ AI ခန့်မှန်းချက်နှင့် တကယ့်ပွဲရလဒ် ကိုက်ညီမှု ရှိပါသည်။")
