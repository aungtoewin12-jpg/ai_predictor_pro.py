import os
import pandas as pd
import streamlit as st
from mm_engine import fetch_league_pack, fetch_h2h_history, run_tipster_model, scan_matches_by_date

st.set_page_config(page_title="AI Football Tipster Pro", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Tipster & Daily Match Scanner")
st.caption("နေ့ရက်အလိုက် ထိုးသားအများဆုံးနှင့် နိုင်ခြေအမြင့်ဆုံး ပွဲစဉ်ဇယား • ပွဲတစ်ပွဲချင်းစီ Detail Analysis & မြန်မာကြေး နှိုင်းယှဉ်ချက်")

LEAGUES = {"Premier League (PL)": "PL", "La Liga (PD)": "PD", "Bundesliga (BL1)": "BL1", "Serie A (SA)": "SA", "Ligue 1 (FL1)": "FL1", "Champions League (CL)": "CL", "Championship (ELC)": "ELC", "Eredivisie (DED)": "DED", "Primeira Liga (PPL)": "PPL", "Manual Input (ကိုယ်တိုင်ထည့်မည်)": "MANUAL"}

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

tab1, tab2, tab3 = st.tabs([
    "📊 နေ့ရက်အလိုက် နိုင်ခြေအမြင့်ဆုံး & ထိုးသားအများဆုံး ဇယား",
    "🎯 ပွဲတစ်ပွဲချင်းစီ Detail Analysis & မြန်မာကြေး",
    "🩺 Post-Match Diagnosis (Error Analysis)"
])

c_top1, c_top2 = st.columns([2, 1])
sel_lg = c_top1.selectbox("🏆 လိဂ်ရွေးချယ်ပါ (Select League)", list(LEAGUES.keys()))
l_code = LEAGUES[sel_lg]
if l_code != "MANUAL" and not api_token:
    api_token = c_top2.text_input("API Token", type="password")

api_teams, up_matches, warn_msg = cached_league(l_code, api_token)
if warn_msg:
    st.warning(warn_msg)

with tab1:
    st.subheader("📅 နေ့ရက်အလိုက် နိုင်ခြေအမြင့်ဆုံး နှင့် ထိုးသားအများဆုံး ပွဲစဉ်များ")
    if up_matches:
        avail_dates = sorted(list(set(m["date"] for m in up_matches)))
        f_col1, f_col2 = st.columns([1, 2])
        sel_date = f_col1.selectbox("📆 နေ့ရက် ရွေးချယ်ပါ (မြန်မာစံတော်ချိန်)", ["ALL (ရက်စွဲအားလုံး)"] + avail_dates)
        sort_mode = f_col2.radio("စီစဉ်ပြသမည့် ပုံစံ (Sort By)", ["🏆 အနိုင်ရနိုင်ခြေ ရာခိုင်နှုန်း အမြင့်ဆုံးအလိုက်", "🔥 ထိုးသားအများဆုံး (Public Action) အလိုက်"], horizontal=True)

        date_filter = "ALL" if sel_date.startswith("ALL") else sel_date
        ranked_rows = scan_matches_by_date(up_matches, api_teams, weights, date_filter)
        if sort_mode.startswith("🔥"):
            ranked_rows.sort(key=lambda x: x["public_score"], reverse=True)

        if ranked_rows:
            df_rank = pd.DataFrame(ranked_rows)
            display_cols = ["ရက်စွဲ (MMT)", "အချိန်", "ပွဲစဉ်", "နိုင်ခြေအမြင့်ဆုံးအသင်း", "အနိုင်ရနိုင်ခြေ (%)", "ထိုးသားအများဆုံး အခြေအနေ", "AI ခန့်မှန်းကြေး", "ဂိုးပေါ်/အောက်", "ဖြစ်နိုင်ခြေရလဒ်"]
            st.dataframe(df_rank[display_cols], use_container_width=True, hide_index=True, column_config={"အနိုင်ရနိုင်ခြေ (%)": st.column_config.ProgressColumn("အနိုင်ရနိုင်ခြေ (%)", format="%.1f%%", min_value=0, max_value=100)})

            st.divider()
            st.markdown("### 🔍 ဇယားထဲမှ ပွဲတစ်ပွဲချင်းစီကို ရွေးချယ်၍ အသေးစိတ် (Detail Analysis) ကြည့်ရန်")
            pick_from_table = st.selectbox("အသေးစိတ် ကြည့်ရှုလိုသည့် ပွဲစဉ်ကို ရွေးချယ်ပါ", [r["label"] for r in ranked_rows], key="table_detail_picker")
            st.session_state["selected_match_label"] = pick_from_table

            chosen_preview = next((m for m in up_matches if m["label"] == pick_from_table), None)
            if chosen_preview:
                p_ht, p_at, p_id = chosen_preview["home"], chosen_preview["away"], chosen_preview["id"]
                hs = api_teams.get(p_ht, {"gf": 1.45, "ga": 1.35, "form": 50})
                as_ = api_teams.get(p_at, {"gf": 1.35, "ga": 1.45, "form": 50})
                h2h_r, h2h_e, h2h_g = cached_h2h(p_id, p_ht, api_token)
                prev_res = run_tipster_model({"gf": hs["gf"], "ga": hs["ga"], "xg": hs["gf"], "xga": hs["ga"], "form": hs["form"]}, {"gf": as_["gf"], "ga": as_["ga"], "xg": as_["gf"], "xga": as_["ga"], "form": as_["form"]}, weights, {"h2h_edge": h2h_e, "h_att_out": False, "h_def_out": False, "a_att_out": False, "a_def_out": False, "h_fatigue": False, "a_fatigue": False, "h_must_win": False, "a_must_win": False}, "Home (အိမ်ကွင်း)", "0=50", "2+50")

                qc1, qc2, qc3, qc4 = st.columns(4)
                qc1.metric(f"🏠 {p_ht} နိုင်ခြေ", f"{prev_res['ph']}%", f"Form: {hs['form']}%")
                qc2.metric("🤝 သရေကျနိုင်ခြေ", f"{prev_res['pd']}%", f"Top Score: {', '.join(prev_res['scores'])}")
                qc3.metric(f"✈️ {p_at} နိုင်ခြေ", f"{prev_res['pa']}%", f"Form: {as_['form']}%")
                qc4.metric("🇲🇲 AI ခန့်မှန်းကြေး", f"{prev_res['ai_fav'].split()[0]} ({prev_res['f_mm']})", f"O/U: {prev_res['f_ou']}")

                if h2h_r:
                    with st.expander(f"📜 {p_ht} vs {p_at} ထိပ်တိုက်တွေ့ဆုံမှု (H2H) မှတ်တမ်း ({len(h2h_r)} ပွဲ)"):
                        st.dataframe(pd.DataFrame(h2h_r), use_container_width=True, hide_index=True)
                st.info("💡 ဒဏ်ရာရ စာရင်း၊ ပွဲပန်းမှု နှင့် မြန်မာကြေး (ဥပမာ 1-50, 3-50) ကိုယ်တိုင်ထည့်သွင်း နှိုင်းယှဉ်ရန် အပေါ်ဘက်ရှိ **'🎯 ပွဲတစ်ပွဲချင်းစီ Detail Analysis & မြန်မာကြေး'** Tab ကို နှိပ်ပါ။")
        else:
            st.info("ရွေးချယ်ထားသော နေ့ရက်အတွက် ပွဲစဉ် မရှိပါ။")
    else:
        st.info("API မှ ပွဲစဉ်ဇယား မရရှိသေးပါ (သို့မဟုတ်) Manual Input ကို ရွေးချယ်ထားပါ။")

with tab2:
    def_h, def_a, match_id = "Arsenal", "Chelsea", None
    if up_matches:
        labels = [m["label"] for m in up_matches]
        saved_lbl = st.session_state.get("selected_match_label", labels[0])
        default_idx = labels.index(saved_lbl) if saved_lbl in labels else 0
        sel_m = st.selectbox("🎯 အသေးစိတ် ခွဲခြမ်းစိတ်ဖြာမည့် ပွဲစဉ်ရွေးချယ်ပါ", labels, index=default_idx)
        chosen = next((m for m in up_matches if m["label"] == sel_m), up_matches[0])
        def_h, def_a, match_id = chosen["home"], chosen["away"], chosen["id"]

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

    h2h_recs, auto_h2h_edge, avg_h2h_g = cached_h2h(match_id, hn, api_token)
    with st.expander(f"📜 Head-to-Head (ထိပ်တိုက်တွေ့ဆုံမှု မှတ်တမ်း): {hn} vs {an}", expanded=bool(h2h_recs)):
        if h2h_recs:
            st.write(f"နောက်ဆုံး **{len(h2h_recs)}** ပွဲ တွေ့ဆုံမှုတွင် ပျမ်းမျှသွင်းဂိုး: **{avg_h2h_g} ဂိုး** | အိမ်ရှင် H2H အားသာချက်: **{auto_h2h_edge:+d}%**")
            st.dataframe(pd.DataFrame(h2h_recs), use_container_width=True, hide_index=True)
        else:
            st.caption("API မှ H2H မှတ်တမ်း မရရှိသေးပါ (အောက်ပါ Slider တွင် ကိုယ်တိုင်ချိန်ညှိနိုင်ပါသည်)။")
        h2h_edge = st.slider("H2H အားသာချက် ချိန်ညှိရန် (-50% Away to +50% Home)", -50, 50, int(auto_h2h_edge), key=f"h2h_{hn}_{an}")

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

    st.subheader("🇲🇲 မြန်မာကြေး (Myanmar Body & Goal Total) ထည့်သွင်းပါ")
    mc1, mc2, mc3 = st.columns(3)
