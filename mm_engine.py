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
    if sg == "=":
        return b
    return b - pct * 0.5 if sg == "-" else b + pct * 0.5

def fmt_mm(diff):
    ad = abs(diff)
    b = int(round(ad))
    pct = int(round(abs(ad - b) * 200))
    if pct < 5:
        return f"{b}="
    return f"{b}-{pct}" if (ad - b) < 0 else f"{b}+{pct}"

def eval_mm(mat, fav_side, hdp_s, ou_s):
    hdp, ou = parse_mm(hdp_s), parse_mm(ou_s)
    fp = dp = op = up = 0.0
    for i in range(9):
        for j in range(9):
            p = mat[i, j]
            mh = ((i - j) if "Home" in fav_side else (j - i)) - hdp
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

def to_mm_time(utc_str):
    try:
        dt = datetime.strptime(utc_str[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc) + timedelta(hours=6, minutes=30)
        return dt.strftime("%Y-%m-%d"), dt.strftime("%I:%M %p")
    except Exception:
        return utc_str[:10], utc_str[11:16]

def _empty_team():
    return {
        "gf": 1.4, "ga": 1.3, "form": 50, "pos": 10,
        "TOTAL": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0},
        "HOME": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0},
        "AWAY": {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0}
    }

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
                    for r in g.get("table", []):
                        nm, pl = r["team"]["name"], r.get("playedGames", 0)
                        stats.setdefault(nm, _empty_team())
                        stats[nm]["TOTAL"] = {
                            "p": pl, "w": r.get("won", 0), "d": r.get("draw", 0),
                            "l": r.get("lost", 0), "gf": r.get("goalsFor", 0),
                            "ga": r.get("goalsAgainst", 0), "pts": r.get("points", 0)
                        }
                        fm = (r.get("form", "") or "").replace(",", "")
                        pts_f = sum(3 if c == "W" else (1 if c == "D" else 0) for c in fm)
                        stats[nm]["gf"] = round(r.get("goalsFor", 0) / max(pl, 1), 2)
                        stats[nm]["ga"] = round(r.get("goalsAgainst", 0) / max(pl, 1), 2)
                        stats[nm]["form"] = round((pts_f / max(len(fm) * 3, 1)) * 100) if fm else 50
                        stats[nm]["pos"] = r.get("position", 10)
        elif r1.status_code == 429:
            warn = "⏳ API Rate Limit (429): ၁ မိနစ်ခန့် စောင့်ပြီးမှ ပြန်လည်စစ်ဆေးပါ။"
    except Exception as e:
        warn = str(e)

    try:
        r2 = requests.get(f"https://{host}/v4/competitions/{lcode}/matches", headers=hdr, timeout=12)
        if r2.status_code == 200:
            for m in r2.json().get("matches", []):
                st_m = m.get("status")
                ht, at = m["homeTeam"]["name"], m["awayTeam"]["name"]
                stats.setdefault(ht, _empty_team())
                stats.setdefault(at, _empty_team())
                if st_m == "FINISHED":
                    sc = m.get("score", {}).get("fullTime", {})
                    hg, ag = sc.get("home"), sc.get("away")
                    if hg is not None and ag is not None:
                        stats[ht]["HOME"]["p"] += 1
                        stats[ht]["HOME"]["gf"] += hg
                        stats[ht]["HOME"]["ga"] += ag
                        stats[at]["AWAY"]["p"] += 1
                        stats[at]["AWAY"]["gf"] += ag
                        stats[at]["AWAY"]["ga"] += hg
                        if hg > ag:
                            stats[ht]["HOME"]["w"] += 1
                            stats[ht]["HOME"]["pts"] += 3
                            stats[at]["AWAY"]["l"] += 1
                        elif hg < ag:
                            stats[at]["AWAY"]["w"] += 1
                            stats[at]["AWAY"]["pts"] += 3
                            stats[ht]["HOME"]["l"] += 1
                        else:
                            stats[ht]["HOME"]["d"] += 1
                            stats[ht]["HOME"]["pts"] += 1
                            stats[at]["AWAY"]["d"] += 1
                            stats[at]["AWAY"]["pts"] += 1
                elif st_m in ["SCHEDULED", "TIMED"] and len(matches) < 35:
                    dt, tm = to_mm_time(m.get("utcDate", ""))
                    matches.append({
                        "id": m["id"], "date": dt, "time": tm,
                        "label": f"[{dt} • {tm}] {ht} vs {at}",
                        "home": ht, "away": at
                    })
    except Exception:
        pass
    return stats, matches, warn

def fetch_h2h_history(match_id, home_name, away_name, token):
    if not token or not match_id:
        return [], 0, 2.5, {}
    host = "api." + "football-data" + ".org"
    hdr = {"X-Auth-Token": token.strip()}
    recs, h_pts, tot_pts, tot_g = [], 0, 0, 0
    vs = {"h_home_w": 0, "h_home_d": 0, "h_home_l": 0, "h_away_w": 0, "h_away_d": 0, "h_away_l": 0}
    try:
        r = requests.get(f"https://{host}/v4/matches/{match_id}/head2head", headers=hdr, params={"limit": 10}, timeout=10)
        if r.status_code == 200:
            for m in r.json().get("matches", []):
                sc = m.get("score", {}).get("fullTime", {})
                hg, ag = sc.get("home"), sc.get("away")
                if hg is None or ag is None:
                    continue
                ht, at = m["homeTeam"]["name"], m["awayTeam"]["name"]
                v_txt = f"{home_name} အိမ်ကွင်း" if ht == home_name else f"{away_name} အိမ်ကွင်း"
                recs.append({
                    "ရက်စွဲ": m.get("utcDate", "")[:10],
                    "ကွင်းအခြေအနေ": v_txt,
                    "အိမ်ရှင်": ht,
                    "ရလဒ်": f"{hg} - {ag}",
                    "ဧည့်သည်": at
                })
                tot_g += (hg + ag)
                tot_pts += 3
                if ht == home_name:
                    if hg > ag:
                        h_pts += 3
                        vs["h_home_w"] += 1
                    elif hg == ag:
                        h_pts += 1
                        vs["h_home_d"] += 1
                    else:
                        vs["h_home_l"] += 1
                else:
                    if ag > hg:
                        h_pts += 3
                        vs["h_away_w"] += 1
                    elif hg == ag:
                        h_pts += 1
                        vs["h_away_d"] += 1
                    else:
                        vs["h_away_l"] += 1
    except Exception:
        pass
    if not recs:
        return [], 0, 2.5, vs
    edge = int(round(((h_pts / tot_pts) - 0.5) * 100))
    return recs, edge, round(tot_g / len(recs), 2), vs

def run_tipster_model(hd, ad, w, pm, fav_side, hdp_s, ou_s):
    wx, lg = w["xg"], 1.42
    ha = hd["gf"] * (1 - wx) + hd["xg"] * wx
    hdb = hd["ga"] * (1 - wx) + hd["xga"] * wx
    aa = ad["gf"] * (1 - wx) + ad["xg"] * wx
    adb = ad["ga"] * (1 - wx) + ad["xga"] * wx

    lh = (ha / lg) * (adb / lg) * lg * w["home"] * (1 + ((hd["form"] - 50) / 100.0) * w["form"]) * (1 + (pm["h2h_edge"] / 100.0) * w["h2h"])
    la = (aa / lg) * (hdb / lg) * lg * (1 + ((ad["form"] - 50) / 100.0) * w["form"]) * (1 - (pm["h2h_edge"] / 100.0) * w["h2h"])

    if pm["h_att_out"]:
        lh *= 0.85
    if pm["h_def_out"]:
        la *= 1.15
    if pm["a_att_out"]:
        la *= 0.85
    if pm["a_def_out"]:
        lh *= 1.15
    if pm["h_fatigue"]:
        lh *= 0.92
    if pm["a_fatigue"]:
        la *= 0.92
    if pm["h_must_win"]:
        lh *= 1.08
    if pm["a_must_win"]:
        la *= 1.08

    lh, la = max(lh, 0.15), max(la, 0.15)
    mat = np.zeros((9, 9))
    for i in range(9):
        for j in range(9):
            if i == 0 and j == 0:
                dc = 1 + (lh * la * 0.13)
            elif i == 0 and j == 1:
                dc = 1 - (lh * 0.13)
            elif i == 1 and j == 0:
                dc = 1 - (la * 0.13)
            elif i == 1 and j == 1:
                dc = 1.13
            else:
                dc = 1.0
            mat[i, j] = poisson.pmf(i, lh) * poisson.pmf(j, la) * dc
    mat /= np.sum(mat)

    ph = np.sum(np.tril(mat, -1)) * 100
    pd_p = np.sum(np.diag(mat)) * 100
    pa = np.sum(np.triu(mat, 1)) * 100
    o25 = sum(mat[i, j] for i in range(9) for j in range(9) if i + j > 2.5) * 100
    u25 = 100.0 - o25
    fp, dp, op, up = eval_mm(mat, fav_side, hdp_s, ou_s) 
