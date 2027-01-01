import os
import pandas as pd
import streamlit as st
from mm_engine import fetch_league_pack, fetch_h2h_history, run_tipster_model

st.set_page_config(page_title="AI Football Tipster Pro", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Tipster & Match Diagnosis System")
st.caption("Dixon-Coles Goal Model • Feature Engineering • Head-to-Head History • Pre-Match Analysis • Post-Match Diagnosis")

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
def cached_h2h(mid, hname, token):
    return fetch_h2h_history(mid, hname, token)

st.sidebar.header("⚙️ Model Feature Weights")
weights = {
    "xg": st.sidebar.slider("xG Weight (vs Actual Goals)", 0.0, 1.0, 0.65, 0.05),
    "form": st.sidebar.slider("Recent Form Weight", 0.0, 0.5, 0.20, 0.05),
    "h2h": st.sidebar.slider("Head-to-Head Weight", 0.0, 0.5, 0.15, 0.05),
    "home": st.sidebar.slider("Home Advantage", 1.00, 1.30, 1.12, 0.02)
}

tab1, tab2 = st.tabs(["🎯 AI Tipster & မြန်မာကြေး ခန့်မှန်းချက်", "🩺 Post-Match Diagnosis (Error Analysis)"])

with tab1:
    c1, c2 = st.columns([2, 1])
    sel_lg = c1.selectbox("1️⃣ လိဂ်ရွေးချယ်ပါ (Select League)", list(LEAGUES.keys()))
    l_code = LEAGUES[sel_lg]
    if l_code != "MANUAL" and not api_token:
        api_token = c2.text_input("API Token", type="password")
    api_teams, up_matches, warn_msg = cached_league(l_code, api_token)
    if warn_msg:
        st.warning(warn_msg)

    def_h, def_a, match_id = "Arsenal", "Chelsea", None
    if up_matches:
        labels = [m["label"] for m in up_matches]
        sel_m = st.selectbox("2️⃣ ကန်မည့် ပွဲစဉ်ရွေးချယ်ပါ (Upcoming Match)", labels)
        chosen = next((m for m in up_matches if m["label"] == sel_m), up_matches[0])
        def_h, def_a, match_id = chosen["home"], chosen["away"], chosen["id"]

    t_list = sorted(list(api_teams.keys()))
    st.divider()

    # Feature Engineering Inputs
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

    # Head-to-Head Result History Section
    h2h_recs, auto_h2h_edge, avg_h2h_g = cached_h2h(match_id, hn, api_token)
    with st.expander(f"📜 Head-to-Head (ထိပ်တိုက်တွေ့ဆုံမှု မှတ်တမ်း): {hn} vs {an}", expanded=bool(h2h_recs)):
        if h2h_recs:
            st.write(f"နောက်ဆုံး **{len(h2h_recs)}** ပွဲ တွေ့ဆုံမှုတွင် ပျမ်းမျှသွင်းဂိုး: **{avg_h2h_g} ဂိုး** | အိမ်ရှင် H2H အားသာချက်: **{auto_h2h_edge:+d}%**")
            st.dataframe(pd.DataFrame(h2h_recs), use_container_width=True, hide_index=True)
        else:
            st.caption("API မှ H2H မှတ်တမ်း မရရှိသေးပါ (အောက်ပါ Slider တွင် ကိုယ်တိုင်ချိန်ညှိနိုင်ပါသည်)။")
        h2h_edge = st.slider("H2H အားသာချက် ချိန်ညှိရန် (-50% Away to +50% Home)", -50, 50, int(auto_h2h_edge), key=f"h2h_{hn}_{an}")

    # Pre-Match Data Analysis Section
    st.subheader("📋 Pre-Match Data Analysis (ပွဲကြို အခြေအနေများ)")
    pm1, pm2, pm3, pm4 = st.columns(4)
    h_att_out = pm1.checkbox(f"{hn}: တိုက်စစ်မှူး ဒဏ်ရာရ (-15%)", key=f"hatt_{hn}")
    h_def_out = pm1.checkbox(f"{hn}: ခံစစ်မှူး ဒဏ်ရာရ (+15% Opp)", key=f"hdef_{hn}")
    a_att_out = pm2.checkbox(f"{an}: တိုက်စစ်မှူး ဒဏ်ရာရ (-15%)", key=f"aatt_{an}")
    a_def_out = pm2.checkbox(f"{an}: ခံစစ်မှူး ဒဏ်ရာရ (+15% Opp)", key=f"adef_{an}")
    h_fatigue = pm3.checkbox(f"{hn}: ပွဲပန်းနေမှု ရှိ (-8%)", key=f"hfat_{hn}")
    a_fatigue = pm3.checkbox(f"{an}: ပွဲပန်းနေမှု ရှိ (-8%)", key=f"afat_{an}")
    h_must = pm4.checkbox(f"{hn}: မဖြစ်မနေ နိုင်ရမည့်ပွဲ (+8%)", key=f"hmust_{hn}")
    a_must = pm4.checkbox(f"{an}: မဖြစ်မနေ နိုင်ရမည့်ပွဲ (+8%)", key=f"amust_{an}")

    # Myanmar Odds Section
    st.subheader("🇲🇲 မြန်မာကြေး (Myanmar Body & Goal Total) ထည့်သွင်းပါ")
    mc1, mc2, mc3 = st.columns(3)
    fav_side = mc1.selectbox("အပေါ်ကြေးပေးထားသည့် အသင်း", ["Home (အိမ်ကွင်း)", "Away (အဝေးကွင်း)"])
    mm_hdp = mc2.text_input("ဘော်ဒီကြေး (ဥပမာ 1-50, 0=50, 2+30)", "1-50")
    mm_ou = mc3.text_input("ဂိုးပေါင်းကြေး (ဥပမာ 3-50, 2+80, 3=)", "3-50")

    pre_payload = {
        "h2h_edge": h2h_edge,
        "h_att_out": h_att_out, "h_def_out": h_def_out,
        "a_att_out": a_att_out, "a_def_out": a_def_out,
        "h_fatigue": h_fatigue, "a_fatigue": a_fatigue,
        "h_must_win": h_must, "a_must_win": a_must
    }
    res = run_tipster_model(
        {"gf": hgf, "ga": hga, "xg": hxg, "xga": hxga, "form": hfm},
        {"gf": agf, "ga": aga, "xg": axg, "xga": axga, "form": afm},
        weights, pre_payload, fav_side, mm_hdp, mm_ou
    )

    st.divider()
    st.subheader(f"🏆 AI Tipster အနီးစပ်ဆုံး ခန့်မှန်းချက်: {hn} vs {an} (Confidence: {res['conf']}%)")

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
    r1.success(f"### ⚽ အနိုင်/အရှုံး ခန့်မှန်းချက်\n**{win_v}**\n\n* အိမ်ကွင်းနိုင်ခြေ: **{res['ph']}%** | သရေ: **{res['pd']}%** | အဝေးကွင်းနိုင်ခြေ: **{res['pa']}%**\n* အနီးစပ်ဆုံး ဂိုးရလဒ်များ: **{', '.join(res['scores'])}**")
    r2.info(f"### 📊 ဂိုးပေါ် / ဂိုးအောက် (Goal Over/Under)\n**{o_pick}**\n\n* AI ခန့်မှန်း စုစုပေါင်းသွင်းဂိုး: **{res['tot']} ဂိုး**\n* ဂိုးပေါ် (Over) နိုင်ခြေ: **{res['op']}%** | ဂိုးအောက် (Under) နိုင်ခြေ: **{res['up']}%**")

    st.markdown("### 🇲🇲 မြန်မာကြေး နှင့် AI ကြေး နှိုင်းယှဉ်ချက် ဇယား")
    st.table(pd.DataFrame([
        {
            "အမျိုးအစား": "ဘော်ဒီကြေး (Handicap)",
            "ဖွင့်လှစ်ထားသည့် မြန်မာကြေး": f"{fav_nm} ({mm_hdp})",
            "AI တွက်ချက်မှု (Fair Line)": f"{res['ai_fav'].split()[0]} ({res['f_mm']})",
            "Tipster ရွေးချယ်မှု အကြံပြုချက်": b_pick
        },
        {
            "အမျိုးအစား": "ဂိုးပေါင်းကြေး (Goal O/U)",
            "ဖွင့်လှစ်ထားသည့် မြန်မာကြေး": f"ဂိုးပေါင်း ({mm_ou})",
            "AI တွက်ချက်မှု (Fair Line)": f"ဂိုးပေါင်း ({res['f_ou']})",
            "Tipster ရွေးချယ်မှု အကြံပြုချက်": o_pick
        }
    ]))

with tab2:
    st.header("🩺 Post-Match Diagnosis (Error Analysis)")
    st.caption("ပွဲပြီးဆုံးချိန်တွင် AI ခန့်မှန်းချက်နှင့် တကယ့်ပွဲရလဒ် ကွာဟမှုကို ခွဲခြမ်းစိတ်ဖြာပြီး မော်ဒယ် အလေးချိန်များကို ချိန်ညှိပါ။")
    dc1, dc2 = st.columns(2)
    pxh = dc1.number_input("AI ခန့်မှန်း အိမ်ရှင်ဂိုး", 0.0, 6.0, float(res["lh"]), 0.05)
    pxa = dc1.number_input("AI ခန့်မှန်း ဧည့်သည်ဂိုး", 0.0, 6.0, float(res["la"]), 0.05)
    agh = dc2.number_input("တကယ်သွင်းခဲ့သည့် အိမ်ရှင်ဂိုး", 0, 15, 1, 1)
    aga_m = dc2.number_input("တကယ်သွင်းခဲ့သည့် ဧည့်သည်ဂိုး", 0, 15, 2, 1)
    axh = dc2.number_input("ပွဲတွင်း အိမ်ရှင် xG (သိရှိပါက)", 0.0, 6.0, float(res["lh"]), 0.05)
    axa = dc2.number_input("ပွဲတွင်း ဧည့်သည် xG (သိရှိပါက)", 0.0, 6.0, float(res["la"]), 0.05)
    rc = st.selectbox("ပွဲအတွင်း မမျှော်လင့်သော ဖြစ်ရပ်", [
        "ပုံမှန်အတိုင်း ပြီးဆုံး",
        "အိမ်ရှင် အနီကတ်ထိ",
        "ဧည့်သည် အနီကတ်ထိ",
        "စောစီးစွာ ပင်နယ်တီ / ကိုယ့်ဂိုးကိုယ်သွင်း"
    ])
    if st.button("🔎 Error Analysis ပြုလုပ်မည်", type="primary"):
        if rc != "ပုံမှန်အတိုင်း ပြီးဆုံး":
            st.warning(f"External Anomaly ({rc}): ပွဲအတွင်း မမျှော်လင့်သော ဖြစ်ရပ်ကြောင့် ရလဒ်ပြောင်းလဲခြင်း ဖြစ်ပါသည်။ Sidebar ရှိ မော်ဒယ် Parameter များကို ပြင်ရန် မလိုအပ်ပါ။")
        elif abs(agh - axh) > 1.0 or abs(aga_m - axa) > 1.0:
            st.info("Finishing Luck / Variance: ဂိုးသွင်းကံခေမှု (သို့) အဆုံးသတ် သေချာမှုကြောင့် ရလဒ်ကွာဟခြင်း ဖြစ်သည်။ xG Weight ကို ဆက်လက်အသုံးပြုနိုင်ပါသည်။")
        elif abs(pxh - axh) > 0.75 or abs(pxa - axa) > 0.75:
            st.error("Structural Model Error: ခန့်မှန်းဂိုးနှင့် တကယ့်စွမ်းဆောင်ရည် ကွာဟနေပါသဖြင့် ဘယ်ဘက် Sidebar ရှိ Recent Form Weight သို့မဟုတ် Head-to-Head Weight ကို တိုးမြှင့်ချိန်ညှိပါ။")
        else:
            st.success("✅ Accurate Tipster Model: AI ခန့်မှန်းချက်နှင့် တကယ့်ပွဲရလဒ် တစ်ထပ်တည်းနီးပါး ကိုက်ညီမှု ရှိပါသည်။")
