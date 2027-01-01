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
                stype = g.get("type")  # TOTAL, HOME, AWAY
                for row in g.get("table", []):
                    nm = row["team"]["name"]
                    stats.setdefault(nm, {
                        "gf": 1.4, "ga": 1.3, "form": 50, "pos": 10,
                        "TOTAL": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0},
                        "HOME": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0},
                        "AWAY": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0}
                    })
                    pl = row.get("playedGames", 0)
                    rec = {
                        "p": pl, "w": row.get("won", 0), "d": row.get("draw", 0), "l": row.get("lost", 0),
                        "gf": row.get("goalsFor", 0), "ga": row.get("goalsAgainst", 0), "pts": row.get("points", 0)
                    }
                    if stype in ["TOTAL", "HOME", "AWAY"]:
                        stats[nm][stype] = rec
                    if stype == "TOTAL":
                        p_safe = max(pl, 1)
                        fm = (row.get("form", "") or "").replace(",", "")
                        pts_f = sum(3 if c == "W" else (1 if c == "D" else 0) for c in fm)
                        stats[nm]["gf"] = round(row.get("goalsFor", 0) / p_safe, 2)
                        stats[nm]["ga"] = round(row.get("goalsAgainst", 0) / p_safe, 2)
                        stats[nm]["form"] = round((pts_f / max(len(fm) * 3, 1)) * 100) if fm else 50
                        stats[nm]["pos"] = row.get("position", 10)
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
                matches.append({"id": m["id"], "date": mm_date, "time": mm_time, "label": f"[{mm_date} • {mm_time}] {ht} vs {at}", "home": ht, "away": at})
                for t in [ht, at]:
                    stats.setdefault(t, {
                        "gf": 1.4, "ga": 1.35, "form": 50, "pos": 10,
                        "TOTAL": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0},
                        "HOME": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0},
                        "AWAY": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0}
                    })
    except Exception:
        pass
    return stats, matches, warn

def fetch_h2h_history(match_id, home_name, away_name, token):
    if not token or not match_id:
        return [], 0, 2.5, {}
    host = "api." + "football-data" + ".org"
    hdr = {"X-Auth-Token": token.strip()}
    records, h_pts, tot_pts, tot_goals = [], 0, 0, 0
    ven_summary = {"h_home_w": 0, "h_home_d": 0, "h_home_l": 0, "h_away_w": 0, "h_away_d": 0, "h_away_l": 0}
    try:
        r = requests.get(f"https://{host}/v4/matches/{match_id}/head2head", headers=hdr, params={"limit": 10}, timeout=10)
        if r.status_code == 200:
            for m in r.json().get("matches", []):
                sc = m.get("score", {}).get("fullTime", {})
                hg, ag = sc.get("home"), sc.get("away")
                if hg is None or ag is None:
                    continue
                ht, at = m["homeTeam"]["name"], m["awayTeam"]["name"]
                venue_tag = f"{home_name} အိမ်ကွင်း" if ht == home_name else f"{away_name} အိမ်ကွင်း"
                records.append({"ရက်စွဲ": m.get("utcDate", "")[:10], "ကွင်းအခြေအနေ": venue_tag, "အိမ်ရှင်": ht, "ရလဒ်": f"{hg} - {ag}", "ဧည့်သည်": at})
                tot_goals += (hg + ag)
                tot_pts += 3
                if ht == home_name:
                    if hg > ag: h_pts += 3; ven_summary["h_home_w"] += 1
                    elif hg == ag: h_pts += 1; ven_summary["h_home_d"] += 1
                    else: ven_summary["h_home_l"] += 1
                else:
                    if ag > hg: h_pts += 3; ven_summary["h_away_w"] += 1
                    elif hg == ag: h_pts += 1; ven_summary["h_away_d"] += 1
                    else: ven_summary["h_away_l"] += 1
    except Exception:
        pass
    if not records:
        return [], 0, 2.5, ven_summary
    return records, int(round(((h_pts / tot_pts) - 0.5) * 100)), round(tot_goals / len(records), 2), ven_summary

def run_tipster_model(hd, ad, w, pre_match, fav_side, hdp_s, ou_s):
    wx, lg = w["xg"], 1.42
    ha, hdb = hd["gf"] * (1 - wx) + hd["xg"] * wx, hd["ga"] * (1 - wx) + hd["xga"] * wx
    aa, adb = ad["gf"] * (1 - wx) + ad["xg"] * wx, ad["ga"] * (1 - wx) + ad["xga"] * wx
    lh = (ha / lg) * (adb / lg) * lg * w["home"] * (1 + ((hd["form"] - 50) / 100.0) * w["form"]) * (1 + (pre_match["h2h_edge"] / 100.0) * w["h2h"])
    la = (aa / lg) * (hdb / lg) * lg * (1 + ((ad["form"] - 50) / 100.0) * w["form"]) * (1 - (pre_match["h2h_edge"] / 100.0) * w["h2h"])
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
            dc = 1 - (lh * la * rho) if (i == 0 and j == 0) else (1 + (lh * rho) if (i == 0 and j == 1) else (1 + (la * rho) if (i == 1 and j == 0) else (1 - rho if (i == 1 and j == 1) else 1.0)))
            mat[i, j] = poisson.pmf(i, lh) * poisson.pmf(j, la) * dc
    mat /= np.sum(mat)
    ph, pd_p, pa = np.sum(np.tril(mat, -1)) * 100, np.sum(np.diag(mat)) * 100, np.sum(np.triu(mat, 1)) * 100
    fp, dp, op, up = eval_mm(mat, fav_side, hdp_s, ou_s)
    scores = [f"{divmod(idx, 9)[0]}-{divmod(idx, 9)[1]}" for idx in np.argsort(mat.ravel())[::-1][:3]]
    conf = min(int(round(55 + max(abs(fp - 50), abs(op - 50), abs(ph - pa) / 2) * 1.4)), 95)
    return {"lh": round(lh, 2), "la": round(la, 2), "tot": round(lh + la, 2), "ph": round(ph, 1), "pd": round(pd_p, 1), "pa": round(pa, 1), "ai_fav": "Home (အိမ်ကွင်း)" if lh >= la else "Away (အဝေးကွင်း)", "f_mm": fmt_mm(lh - la), "f_ou": fmt_mm(lh + la), "fp": fp, "dp": dp, "op": op, "up": up, "scores": scores, "conf": conf}

def scan_matches_by_date(matches, stats, weights, target_date="ALL"):
    rows = []
    default_pre = {"h2h_edge": 0, "h_att_out": False, "h_def_out": False, "a_att_out": False, "a_def_out": False, "h_fatigue": False, "a_fatigue": False, "h_must_win": False, "a_must_win": False}
    for m in matches:
        if target_date != "ALL" and m["date"] != target_date:
            continue
        ht, at = m["home"], m["away"]
        hs = stats.get(ht, {"gf": 1.45, "ga": 1.35, "form": 50, "pos": 10})
        as_ = stats.get(at, {"gf": 1.35, "ga": 1.45, "form": 50, "pos": 10})
        # အိမ်ကွင်း/အဝေးကွင်း သီးသန့် ဂိုးနှုန်းများ ရှိပါက ပိုမိုတိကျစေရန် အသုံးပြုခြင်း
        h_home_rec = hs.get("HOME", {})
        a_away_rec = as_.get("AWAY", {})
        h_gf_use = round(h_home_rec["gf"] / h_home_rec["p"], 2) if h_home_rec.get("p", 0) > 0 else hs["gf"]
        h_ga_use = round(h_home_rec["ga"] / h_home_rec["p"], 2) if h_home_rec.get("p", 0) > 0 else hs["ga"]
