import re
import requests
import numpy as np
from datetime import datetime, timezone, timedelta
from scipy.stats import poisson

def parse_mm(s):
    s = str(s).strip().replace(" ", "")
    m = re.match(r"^(\d+)([+\-=])(\d*)$", s)
    if not m:
        try:
            return float(s)
        except Exception:
            return 0.0
    b, sg = float(m.group(1)), m.group(2)
    pct = float(m.group(3)) / 100.0 if m.group(3) else 0.0
    return b if sg == "=" else (b - pct * 0.5 if sg == "-" else b + pct * 0.5)

def fmt_mm(diff):
    ad = abs(diff)
    b = int(round(ad))
    rem = ad - b
    pct = int(round(abs(rem) * 200))
    return f"{b}=" if pct < 5 else (f"{b}-{pct}" if rem < 0 else f"{b}+{pct}")

def eval_mm(mat, fav_side, hdp_s, ou_s):
    hdp, ou = parse_mm(hdp_s), parse_mm(ou_s)
    fp = dp = op = up = 0.0
    for i in range(9):
        for j in range(9):
            p = mat[i, j]
            mh = ((i - j) if "Home" in fav_side else (j - i)) - hdp
            if mh > 0.25: fp += p
            elif mh > 0: fp += p * 0.75; dp += p * 0.25
            elif mh == 0: fp += p * 0.5; dp += p * 0.5
            elif mh >= -0.25: fp += p * 0.25; dp += p * 0.75
            else: dp += p
            mo = (i + j) - ou
            if mo > 0.25: op += p
            elif mo > 0: op += p * 0.75; up += p * 0.25
            elif mo == 0: op += p * 0.5; up += p * 0.5
            elif mo >= -0.25: op += p * 0.25; up += p * 0.75
            else: up += p
    return round(fp * 100, 1), round(dp * 100, 1), round(op * 100, 1), round(up * 100, 1)

def to_mm_time(utc_str):
    try:
        dt_utc = datetime.strptime(utc_str[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        dt_mm = dt_utc + timedelta(hours=6, minutes=30)
        return dt_mm.strftime("%Y-%m-%d"), dt_mm.strftime("%I:%M %p")
    except Exception:
        return utc_str[:10], utc_str[11:16]

def fetch_league_pack(lcode, token):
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
                        stats[nm] = {
                            "gf": round(row.get("goalsFor", 0) / pl, 2),
                            "ga": round(row.get("goalsAgainst", 0) / pl, 2),
                            "form": round((pts / max(len(fm) * 3, 1)) * 100) if fm else 50,
                            "pos": row.get("position", 10)
                        }
        elif r1.status_code == 429:
            warn = "⏳ API Rate Limit (429): ၁ မိနစ်ခန့် စောင့်ပြီးမှ ပြန်လည်စစ်ဆေးပါ။"
    except Exception as e:
        warn = str(e)
    try:
        r2 = requests.get(f"https://{host}/v4/competitions/{lcode}/matches", headers=hdr, params={"status": "SCHEDULED,TIMED"}, timeout=10)
        if r2.status_code == 200:
            for m in r2.json().get("matches", [])[:35]:
                mm_date, mm_time = to_mm_time(m.get("utcDate", ""))
                ht, at = m["homeTeam"]["name"], m["awayTeam"]["name"]
                matches.append({
                    "id": m["id"],
                    "date": mm_date,
                    "time": mm_time,
                    "label": f"[{mm_date} • {mm_time}] {ht} vs {at}",
                    "home": ht,
                    "away": at
                })
                stats.setdefault(ht, {"gf": 1.45, "ga": 1.35, "form": 50, "pos": 10})
                stats.setdefault(at, {"gf": 1.35, "ga": 1.45, "form": 50, "pos": 10})
    except Exception:
        pass
    return stats, matches, warn

def fetch_h2h_history(match_id, home_name, token):
    if not token or not match_id:
        return [], 0, 2.5
    host = "api." + "football-data" + ".org"
    hdr = {"X-Auth-Token": token.strip()}
    records, h_pts, tot_pts, tot_goals = [], 0, 0, 0
    try:
        r = requests.get(f"https://{host}/v4/matches/{match_id}/head2head", headers=hdr, params={"limit": 10}, timeout=10)
        if r.status_code == 200:
            for m in r.json().get("matches", []):
                sc = m.get("score", {}).get("fullTime", {})
                hg, ag = sc.get("home"), sc.get("away")
                if hg is None or ag is None:
                    continue
                ht, at = m["homeTeam"]["name"], m["awayTeam"]["name"]
                dt = m.get("utcDate", "")[:10]
                records.append({"ရက်စွဲ": dt, "အိမ်ရှင်": ht, "ရလဒ်": f"{hg} - {ag}", "ဧည့်သည်": at})
                tot_goals += (hg + ag)
                tot_pts += 3
                if (ht == home_name and hg > ag) or (at == home_name and ag > hg):
                    h_pts += 3
                elif hg == ag:
                    h_pts += 1
    except Exception:
        pass
    if not records:
        return [], 0, 2.5
    h2h_edge = int(round(((h_pts / tot_pts) - 0.5) * 100))
    avg_h2h_goals = round(tot_goals / len(records), 2)
    return records, h2h_edge, avg_h2h_goals

def run_tipster_model(hd, ad, w, pre_match, fav_side, hdp_s, ou_s):
    wx, lg = w["xg"], 1.42
    ha = hd["gf"] * (1 - wx) + hd["xg"] * wx
    hdb = hd["ga"] * (1 - wx) + hd["xga"] * wx
    aa = ad["gf"] * (1 - wx) + ad["xg"] * wx
    adb = ad["ga"] * (1 - wx) + ad["xga"] * wx

    h_form_m = 1.0 + ((hd["form"] - 50) / 100.0) * w["form"]
    a_form_m = 1.0 + ((ad["form"] - 50) / 100.0) * w["form"]
    h_h2h_m = 1.0 + (pre_match["h2h_edge"] / 100.0) * w["h2h"]
    a_h2h_m = 1.0 - (pre_match["h2h_edge"] / 100.0) * w["h2h"]

    lh = (ha / lg) * (adb / lg) * lg * w["home"] * h_form_m * h_h2h_m
    la = (aa / lg) * (hdb / lg) * lg * a_form_m * a_h2h_m

    if pre_match["h_att_out"]: lh *= 0.85
    if pre_match["h_def_out"]: la *= 1.15
    if pre_match["a_att_out"]: la *= 0.85
    if pre_match["a_def_out"]: lh *= 1.15
    if pre_match["h_fatigue"]: lh *= 0.92
    if pre_match["a_fatigue"]: la *= 0.92
    if pre_match["h_must_win"]: lh *= 1.08
    if pre_match["a_must_win"]: la *= 1.08

    lh, la = max(lh, 0.15), max(la, 0.15)

    mat = np.zeros((9, 9))
    rho = -0.13
    for i in range(9):
        for j in range(9):
            if i == 0 and j == 0: dc = 1 - (lh * la * rho)
            elif i == 0 and j == 1: dc = 1 + (lh * rho)
            elif i == 1 and j == 0: dc = 1 + (la * rho)
            elif i == 1 and j == 1: dc = 1 - rho
            else: dc = 1.0
            mat[i, j] = poisson.pmf(i, lh) * poisson.pmf(j, la) * dc
    mat /= np.sum(mat)

    ph = np.sum(np.tril(mat, -1)) * 100
    pd_p = np.sum(np.diag(mat)) * 100
    pa = np.sum(np.triu(mat, 1)) * 100
    fp, dp, op, up = eval_mm(mat, fav_side, hdp_s, ou_s)
    scores = [f"{divmod(idx, 9)[0]}-{divmod(idx, 9)[1]}" for idx in np.argsort(mat.ravel())[::-1][:3]]

    max_edge = max(abs(fp - 50), abs(op - 50), abs(ph - pa) / 2)
    conf = min(int(round(55 + max_edge * 1.4)), 95)

    return {
        "lh": round(lh, 2), "la": round(la, 2), "tot": round(lh + la, 2),
        "ph": round(ph, 1), "pd": round(pd_p, 1), "pa": round(pa, 1),
        "ai_fav": "Home (အိမ်ကွင်း)" if lh >= la else "Away (အဝေးကွင်း)",
        "f_mm": fmt_mm(lh - la), "f_ou": fmt_mm(lh + la),
        "fp": fp, "dp": dp, "op": op, "up": up,
        "scores": scores, "conf": conf
    }

def scan_matches_by_date(matches, stats, weights, target_date="ALL"):
    rows = []
    default_pre = {
        "h2h_edge": 0, "h_att_out": False, "h_def_out": False,
        "a_att_out": False, "a_def_out": False, "h_fatigue": False,
        "a_fatigue": False, "h_must_win": False, "a_must_win": False
    }
    for m in matches:
        if target_date != "ALL" and m["date"] != target_date:
            continue
        ht, at = m["home"], m["away"]
        hs = stats.get(ht, {"gf": 1.45, "ga": 1.35, "form": 50, "pos": 10})
        as_ = stats.get(at, {"gf": 1.35, "ga": 1.45, "form": 50, "pos": 10})

        res = run_tipster_model(
            {"gf": hs["gf"], "ga": hs["ga"], "xg": hs["gf"], "xga": hs["ga"], "form": hs["form"]},
            {"gf": as_["gf"], "ga": as_["ga"], "xg": as_["gf"], "xga": as_["ga"], "form": as_["form"]},
            weights, default_pre, "Home (အိမ်ကွင်း)", "0=50", "2+50"
        )

        # နိုင်ခြေအမြင့်ဆုံးဘက် တွက်ချက်ခြင်း
        if res["ph"] >= res["pa"]:
            win_team = f"🏠 {ht}"
            win_pct = res["ph"]
            pos_gap = max(0, as_.get("pos", 10) - hs.get("pos", 10))
            form_val = hs["form"]
        else:
            win_team = f"✈️ {at}"
            win_pct = res["pa"]
            pos_gap = max(0, hs.get("pos", 10) - as_.get("pos", 10))
            form_val = as_["form"]

        # ထိုးသားအများဆုံး ဖြစ်နိုင်ခြေ Index (အသင်းကြီး/ဇယားထိပ်ပိုင်း + လက်ရှိခြေစွမ်း + AI နိုင်ခြေ)
        public_heat = min(int(round((win_pct * 0.55) + (form_val * 0.25) + (pos_gap * 1.3))), 99)
        if public_heat >= 75:
            heat_badge = f"🔥 အလွန်များ ({public_heat}%)"
        elif public_heat >= 60:
            heat_badge = f"⚡ များသည် ({public_heat}%)"
        else:
            heat_badge = f"⚖️ ပုံမှန် ({public_heat}%)"

        rows.append({
            "label": m["label"],
            "ရက်စွဲ (MMT)": m["date"],
            "အချိန်": m["time"],
            "ပွဲစဉ်": f"{ht} vs {at}",
            "နိုင်ခြေအမြင့်ဆုံးအသင်း": win_team,
            "အနိုင်ရနိုင်ခြေ (%)": win_pct,
            "ထိုးသားအများဆုံး အခြေအနေ": heat_badge,
            "public_score": public_heat,
            "AI ခန့်မှန်းကြေး": f"{res['ai_fav'].split()[0]} ({res['f_mm']})",
