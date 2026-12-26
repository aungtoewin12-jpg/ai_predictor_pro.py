import re
import requests
import numpy as np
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

def fetch_api_data(lcode, token):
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
                        nm, pl = row["team"]["name"], max(row.get("playedGames", 1), 1)
                        fm = (row.get("form", "") or "").replace(",", "")
                        pts = sum(3 if c == "W" else (1 if c == "D" else 0) for c in fm)
                        stats[nm] = {
                            "gf": round(row.get("goalsFor", 0) / pl, 2),
                            "ga": round(row.get("goalsAgainst", 0) / pl, 2),
                            "form": round((pts / max(len(fm) * 3, 1)) * 100) if fm else 50
                        }
        elif r1.status_code == 429:
            warn = "⏳ API Rate Limit (429): ၁ မိနစ်ခန့် စောင့်ပြီးမှ လိဂ်ပြောင်းရွေးပါ။"
    except Exception as e:
        warn = str(e)
    try:
        r2 = requests.get(f"https://{host}/v4/competitions/{lcode}/matches", headers=hdr, params={"status": "SCHEDULED,TIMED"}, timeout=10)
        if r2.status_code == 200:
            for m in r2.json().get("matches", [])[:25]:
                dt, ht, at = m.get("utcDate", "")[:16].replace("T", " "), m["homeTeam"]["name"], m["awayTeam"]["name"]
                matches.append({"label": f"[{dt} UTC] {ht} vs {at}", "home": ht, "away": at})
                stats.setdefault(ht, {"gf": 1.45, "ga": 1.35, "form": 50})
                stats.setdefault(at, {"gf": 1.35, "ga": 1.45, "form": 50})
    except Exception:
        pass
    return stats, matches, warn

def run_prediction(hd, ad, w, fav_side, hdp_s, ou_s):
    wx, lg = w["xg"], 1.42
    ha, hdb = hd["gf"] * (1 - wx) + hd["xg"] * wx, hd["ga"] * (1 - wx) + hd["xga"] * wx
    aa, adb = ad["gf"] * (1 - wx) + ad["xg"] * wx, ad["ga"] * (1 - wx) + ad["xga"] * wx
    lh = (ha / lg) * (adb / lg) * lg * w["home"] * (1 + ((hd["form"] - 50) / 100) * w["form"]) * (1 + (hd["h2h"] / 100) * w["h2h"])
    la = (aa / lg) * (hdb / lg) * lg * (1 + ((ad["form"] - 50) / 100) * w["form"]) * (1 - (hd["h2h"] / 100) * w["h2h"])
    if hd["att"]: lh *= 0.85
    if hd["def"]: la *= 1.15
    if ad["att"]: la *= 0.85
    if ad["def"]: lh *= 1.15
    lh, la = max(lh, 0.15), max(la, 0.15)
    mat = np.zeros((9, 9))
    for i in range(9):
        for j in range(9):
            dc = 1 - (lh * la * -0.13) if (i == 0 and j == 0) else (1 + (lh * -0.13) if (i == 0 and j == 1) else (1 + (la * -0.13) if (i == 1 and j == 0) else (1 - (-0.13) if (i == 1 and j == 1) else 1.0)))
            mat[i, j] = poisson.pmf(i, lh) * poisson.pmf(j, la) * dc
    mat /= np.sum(mat)
    ph, pd_p, pa = np.sum(np.tril(mat, -1)) * 100, np.sum(np.diag(mat)) * 100, np.sum(np.triu(mat, 1)) * 100
    fp, dp, op, up = eval_mm(mat, fav_side, hdp_s, ou_s)
    scores = [f"{divmod(idx, 9)[0]}-{divmod(idx, 9)[1]}" for idx in np.argsort(mat.ravel())[::-1][:3]]
    return {
        "lh": lh, "la": la, "tot": round(lh + la, 2),
        "ph": ph, "pd": pd_p, "pa": pa,
        "ai_fav": "Home (အိမ်ကွင်း)" if lh >= la else "Away (အဝေးကွင်း)",
        "f_mm": fmt_mm(lh - la), "f_ou": fmt_mm(lh + la),
        "fp": fp, "dp": dp, "op": op, "up": up, "scores": scores
    }
