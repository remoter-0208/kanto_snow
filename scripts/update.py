#!/usr/bin/env python3
"""AI 関東降雪チェッカー: NOAA(AIGFS/AIGEFS)・ECMWF(AIFS-single/AIFS-ENS)から取得し docs/data/latest.json を作る。"""
import datetime as dt, json, os, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, eccodes
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "data", "latest.json")
CITIES = {"前橋": (36.391, 139.061), "宇都宮": (36.566, 139.884), "水戸": (36.342, 140.447),
          "さいたま": (35.862, 139.646), "東京": (35.690, 139.750), "横浜": (35.444, 139.638),
          "千葉": (35.607, 140.106), "所沢": (35.799, 139.469), "富士河口湖町": (35.512, 138.764)}
NAMES = list(CITIES)
SNOW_T_C = 2.0      # NOAA側: 6時間平均2m気温がこれ以下の降水を雪水量とみなす
NDAYS = 10          # 表示日数
DAY_STEP = int(os.getenv("DAY_STEP", "1"))   # 2にすると1日おき
MAX_STEP = 264      # 取得する最大予報時間[h]
JST = dt.timezone(dt.timedelta(hours=9))
S3 = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"
STEPS = list(range(0, MAX_STEP + 1, 6))
FMT = "%Y-%m-%dT%H:%M:%SZ"

S = requests.Session()
S.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1.5, status_forcelist=[500, 502, 503, 504]), pool_maxsize=32))

# ---------- GRIB 読み出し ----------
_grid = {}
def _weights(gid):
    key = (eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj"))
    if key not in _grid:
        ws = []
        for lat, lon in CITIES.values():
            n = eccodes.codes_grib_find_nearest(gid, lat, lon % 360, npoints=4)
            d = 1 / np.maximum([x.distance for x in n], 1e-3)
            ws.append((np.array([x.index for x in n]), d / d.sum()))
        _grid[key] = ws
    return _grid[key]

def decode(data):
    """GRIB(bytes)→[(member, var, start, end, 地点配列)] var: t=2m気温[K], p=降水[mm,NOAA], sf=雪水量(累積)[mm,ECMWF]"""
    out, pos = [], 0
    while pos < len(data):
        n = int.from_bytes(data[pos + 8:pos + 16], "big")
        gid = eccodes.codes_new_from_message(data[pos:pos + n]); pos += n
        try:
            sn = eccodes.codes_get(gid, "shortName")
            if sn == "unknown" or sn.isdigit():
                c, p = eccodes.codes_get(gid, "parameterCategory"), eccodes.codes_get(gid, "parameterNumber")
                sn = {(0, 0): "2t", (1, 8): "tp"}.get((c, p), sn)
            var = {"2t": "t", "tp": "p", "sf": "sf"}.get(sn)
            if not var: continue
            try: mem = eccodes.codes_get(gid, "number")
            except Exception: mem = 0
            v = eccodes.codes_get_values(gid)
            arr = np.array([(v[i] * w).sum() for i, w in _weights(gid)])
            if var in ("p", "sf") and eccodes.codes_get(gid, "units") == "m": arr = arr * 1000
            out.append((mem, var, eccodes.codes_get(gid, "startStep"), eccodes.codes_get(gid, "endStep"), arr))
        finally:
            eccodes.codes_release(gid)
    return out

# ---------- 日別集計 ----------
def by_day(init, T, SW):
    """T:{step:K}, SW:{end_step:6h雪水量mm} → {JST日付:(雪水量合計, 日最低気温℃)}（4区間そろった日のみ）"""
    d = {}
    for e, s in SW.items():
        d.setdefault((init + dt.timedelta(hours=e)).astimezone(JST).date(), {"s": {}, "t": {}})["s"][e] = s
    for e, t in T.items():
        if e > 0: d.setdefault((init + dt.timedelta(hours=e)).astimezone(JST).date(), {"s": {}, "t": {}})["t"][e] = t
    return {k: (sum(v["s"].values()), np.min(list(v["t"].values()), 0) - 273.15)
            for k, v in sorted(d.items()) if len(v["s"]) == 4 and len(v["t"]) == 4}

def noaa_daily(init, bufs):
    T, P = {}, {}
    for b in bufs:
        for _, var, a, e, arr in decode(b):
            if var == "t": T[e] = arr
            elif e - a == 6: P[e] = (a, arr)
    SW = {e: np.where(0.5 * (T[a] + T[e]) - 273.15 <= SNOW_T_C, p, 0.0) for e, (a, p) in P.items() if a in T and e in T}
    return by_day(init, T, SW)

def ecmwf_daily(init, msgs):
    T, C = {}, {}
    for _, var, _, e, arr in msgs:
        (T if var == "t" else C)[e] = arr
    SW = {e: np.maximum(C[e] - C[e - 6], 0) for e in C if e - 6 in C}
    return by_day(init, T, SW)

# ---------- NOAA ----------
def noaa_get(url):
    r = S.get(url + ".idx", timeout=60)
    if r.status_code != 200:                       # idxが無ければ全体取得
        r = S.get(url, timeout=180); r.raise_for_status(); return r.content
    L = [l.split(":") for l in r.text.splitlines() if l]
    out = b""
    for i, l in enumerate(L):
        if (l[3] == "TMP" and l[4] == "2 m above ground") or (l[3] == "APCP" and l[4] == "surface"):
            end = int(L[i + 1][1]) - 1 if i + 1 < len(L) else ""
            g = S.get(url, headers={"Range": f"bytes={l[1]}-{end}"}, timeout=180); g.raise_for_status(); out += g.content
    return out

def noaa_url(init, f, mem=None):
    ymd, hh = init.strftime("%Y%m%d"), init.strftime("%H")
    if mem is None: return f"{S3}/aigfs.{ymd}/{hh}/model/atmos/grib2/aigfs.t{hh}z.sfc.f{f:03d}.grib2"
    return f"{S3}/EAGLE_ensemble/aigefs.{ymd}/{hh}/mem{mem:03d}/model/atmos/grib2/aigefs.t{hh}z.sfc.f{f:03d}.grib2"

def noaa_latest():
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    base = now.replace(hour=now.hour // 6 * 6)
    for k in range(6):
        init = base - dt.timedelta(hours=6 * k)
        if S.head(noaa_url(init, MAX_STEP, 30), timeout=30).status_code == 200: return init

def run_noaa(init):
    with ThreadPoolExecutor(16) as ex:
        ens = [noaa_daily(init, list(ex.map(noaa_get, [noaa_url(init, f, m) for f in STEPS]))) for m in range(31)]
        try: master = noaa_daily(init, list(ex.map(noaa_get, [noaa_url(init, f) for f in STEPS])))
        except Exception as e: print("AIGFS master skipped:", e); master = None
    return ens, master

# ---------- ECMWF ----------
def ecmwf_client():
    from ecmwf.opendata import Client
    return Client(source=os.getenv("ECMWF_SOURCE", "ecmwf"))

def ecmwf_latest():
    t = ecmwf_client().latest(model="aifs-ens", stream="enfo", type="pf", step=MAX_STEP, param="2t")
    return t.replace(tzinfo=dt.timezone.utc)

def run_ecmwf(init):
    cl = ecmwf_client()
    def fetch(**kw):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.grib2")
            cl.retrieve(date=init.strftime("%Y%m%d"), time=init.hour, step=STEPS, param=["2t", "sf"], target=p, **kw)
            return open(p, "rb").read()
    def group(msgs):
        g = {}
        for m in msgs: g.setdefault(m[0], []).append(m)
        return [ecmwf_daily(init, v) for _, v in sorted(g.items())]
    ens = group(decode(fetch(model="aifs-ens", stream="enfo", type="cf")))
    for lo in range(1, 51, 5):
        ens += group(decode(fetch(model="aifs-ens", stream="enfo", type="pf", number=list(range(lo, lo + 5)))))
    master = None
    try: master = group(decode(fetch(model="aifs-single", stream="oper", type="fc")))[0]
    except Exception as e: print("AIFS-single master skipped:", e)
    return ens, master

# ---------- JSON ----------
def pack(label, init, ens, master):
    dates = sorted(set.intersection(*[set(m) for m in ens]))[::DAY_STEP][:NDAYS]
    r = lambda a, n: [None if not np.isfinite(x) else round(float(x), n) for x in a]
    ensd = {c: {"tmin": [r([m[d][1][i] for m in ens], 1) for d in dates],
                "swe": [r([m[d][0][i] for m in ens], 2) for d in dates]} for i, c in enumerate(NAMES)}
    ms = None
    if master:
        g = lambda d, k, i: master[d][k][i] if d in master else np.nan
        ms = {c: {"tmin": r([g(d, 1, i) for d in dates], 1), "swe": r([g(d, 0, i) for d in dates], 2)}
              for i, c in enumerate(NAMES)}
    return {"label": label, "init": init.strftime(FMT), "dates": [d.isoformat() for d in dates],
            "members": len(ens), "master": ms, "ens": ensd}

def main():
    state = json.load(open(OUT)) if os.path.exists(OUT) else {"models": {}}
    changed = False
    for key, label, latest, run in (("aigefs", "AIGFS(ENS)", noaa_latest, run_noaa),
                                    ("aifs", "AIFS(ENS)", ecmwf_latest, run_ecmwf)):
        try:
            init = latest()
            # 新しい初期時刻が出ていなければ重い処理をしない
            if not init or init.strftime(FMT) == state["models"].get(key, {}).get("init"): continue
            ens, master = run(init)
            state["models"][key] = pack(label, init, ens, master); changed = True
        except Exception as e:
            print(f"[{key}] failed: {e!r}")
    if changed:
        state["generated"] = dt.datetime.now(dt.timezone.utc).strftime(FMT)
        state["cities"] = NAMES
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(state, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)

if __name__ == "__main__":
    main()
