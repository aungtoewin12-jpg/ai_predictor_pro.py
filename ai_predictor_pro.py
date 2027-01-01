import os
import pandas as pd
import streamlit as st
from mm_engine import fetch_league_pack, fetch_h2h_history, run_tipster_model, scan_matches_by_date

st.set_page_config(page_title="AI Football Tipster Pro", page_icon="⚽", layout="wide")
st.title("⚽ AI Football Tipster & Daily Match Scanner")
st.caption("နေ့ရက်အလိုက် ထိုးသားအများဆုံးနှင့် နိုင်ခြေအမြင့်ဆုံး ပွဲစဉ်ဇယား • အိမ်ကွင်း/အဝေးကွင်း ရမှတ်/ဂိုး မှတ်တမ်း & မြန်မာကြေး")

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
            display_cols = [
                "ရက်စွဲ (MMT)", "အချိန်", "ပွဲစဉ်", "နိုင်ခြေအမြင့်ဆုံးအသင်း",
                "အနိုင်ရနိုင်ခြေ (%)", "ထိုးသားအများဆုံး အခြေအနေ",
                "AI ခန့်မှန်းကြေး", "ဂိုးပေါ်/အောက်", "AI အသေချာဆုံး ရွေးချယ်မှု"
            ]
            st.dataframe(
                df_rank[display_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "အနိုင်ရနိုင်ခြေ (%)": st.column_config.ProgressColumn("အနိုင်ရနိုင်ခြေ (%)", format="%.1f%%", min_value=0, max_value=100)
                }
            )

            st.divider()
            st.markdown("### 🔍 ဇယားထဲမှ ပွဲတစ်ပွဲချင်းစီကို ရွေးချယ်၍ အသေးစိတ် (Detail Analysis) ကြည့်ရန်")
            pick_from_table = st.selectbox("အသေးစိတ် ကြည့်ရှုလိုသည့် ပွဲစဉ်ကို ရွေးချယ်ပါ", [r["label"] for r in ranked_rows], key="table_detail_picker")
            st.session_state["selected_match_label"] = pick_from_table

            chosen_preview = next((m for m in up_matches if m["label"] == pick_from_table), None)
            if chosen_preview:
                p_ht, p_at, p_id = chosen_preview["home"], chosen_preview["away"], chosen_preview["id"]
                hs = api_teams.get(p_ht, {"gf": 1.45, "ga": 1.35, "form": 50})
                as_ = api_teams.get(p_at, {"gf": 1.35, "ga": 1.45, "form": 50})
                h2h_r, h2h_e, h2h_g, ven_sum = cached_h2h(p_id, p_ht, p_at, api_token)

                h_hm_r, a_aw_r = hs.get("HOME", {}), as_.get("AWAY", {})
                hgf_u = round(h_hm_r["gf"] / h_hm_r["p"], 2) if h_hm_r.get("p", 0) > 0 else hs["gf"]
                hga_u = round(h_hm_r["ga"] / h_hm_r["p"], 2) if h_hm_r.get("p", 0) > 0 else hs["ga"]
                agf_u = round(a_aw_r["gf"] / a_aw_r["p"], 2) if a_aw_r.get("p", 0) > 0 else as_["gf"]
                aga_u = round(a_aw_r["ga"] / a_aw_r["p"], 2) if a_aw_r.get("p", 0) > 0 else as_["ga"]

                d_pre_q = {
                    "h2h_edge": h2h_e, "h_att_out": False, "h_def_out": False,
                    "a_att_out": False, "a_def_out": False, "h_fatigue": False,
                    "a_fatigue": False, "h_must_win": False, "a_must_win": False
                }
                prev_res = run_tipster_model(
                    {"gf": hgf_u, "ga": hga_u, "xg": hgf_u, "xga": hga_u, "form": hs["form"]},
                    {"gf": agf_u, "ga": aga_u, "xg": agf_u, "xga": aga_u, "form": as_["form"]},
                    weights, d_pre_q, "Home (အိမ်ကွင်း)", "0=50", "2+50"
                )

                ou_p_txt = f"Over 2.5 ({prev_res['o25']}%)" if prev_res["o25"] >= prev_res["u25"] else f"Under 2.5 ({prev_res['u25']}%)"
                qc1, qc2, qc3, qc4 = st.columns(4)
                qc1.metric(f"🏠 {p_ht} နိုင်ခြေ", f"{prev_res['ph']}%", f"Form: {hs['form']}%")
                qc2.metric("📊 Goal O/U 2.5", ou_p_txt, f"သရေ: {prev_res['pd']}%")
                qc3.metric(f"✈️ {p_at} နိုင်ခြေ", f"{prev_res['pa']}%", f"Form: {as_['form']}%")
                qc4.metric("🇲🇲 AI ခန့်မှန်းကြေး", f"{prev_res['ai_fav'].split()[0]} ({prev_res['f_mm']})", f"O/U: {prev_res['f_ou']}")

                render_venue_and_h2h_tables(p_ht, p_at, api_teams, h2h_r, ven_sum)
                st.info("💡 ဒဏ်ရာရ စာရင်း၊ ပွဲပန်းမှု နှင့် မြန်မာကြေး (ဥပမာ 1-50, 3-50) ကိုယ်တိုင်ထည့်သွင်း နှိုင်းယှဉ်ရန် အပေါ်ဘက်ရှိ **'🎯 ပွဲတစ်ပွဲချင်းစီ Detail Analysis & မြန်မာကြေး'** Tab ကို နှိပ်ပါ။")
        else:
            st.info("ရွေးချယ်ထားသော နေ့ရက်အတွက် ပွဲစဉ် မရှိပါ။")
    else:
        st.info("API မှ ပွဲစဉ်ဇယား မရရှိသေးပါ (သို့မဟုတ်) Manual Input ကို ရွေးချယ်ထားပါ။")

with tab2:
