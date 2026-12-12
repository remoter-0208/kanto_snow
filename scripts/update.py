#!/usr/bin/env python3
"""AI関東降雪チェッカー
NOAA(AIGFS/AIGEFS: NOMADS)・ECMWF(AIFS-single/AIFS-ENS)
GRIB検証 + 壊れたキャッシュ自動修復 + NOMADSレート制限対策
"""

import datetime as dt
import hashlib
import json
import os
import re
import tempfile
import time
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
import eccodes

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# 設定
# ============================================================

SCHEMA_VERSION = 6

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUT = os.path.join(BASE_DIR, "..", "docs", "data", "latest.json")

CACHE_DIR = os.getenv(
    "CACHE_DIR",
    os.path.join(BASE_DIR, "..", ".cache", "grib")
)

# 新規DLがあったときに作るフラグ(ワークフローのキャッシュ保存判定用)
DIRTY_FLAG = os.path.join(os.path.dirname(os.path.abspath(CACHE_DIR)), "dirty")

N_NOAA_MEMBERS = int(os.getenv("N_NOAA_MEMBERS", "30"))
N_ECMWF_MEMBERS = int(os.getenv("N_ECMWF_MEMBERS", "50"))

if not 1 <= N_NOAA_MEMBERS <= 30:
    raise ValueError("N_NOAA_MEMBERS must be 1-30")

if not 1 <= N_ECMWF_MEMBERS <= 51:
    raise ValueError("N_ECMWF_MEMBERS must be 1-51")

NOAA_MEMBERS = list(range(1, N_NOAA_MEMBERS + 1))

# AIFS-ENS: Control 1 + Perturbed (N_ECMWF_MEMBERS - 1)
N_ECMWF_PERTURBED = N_ECMWF_MEMBERS - 1

ECMWF_MEMBERS = (
    np.linspace(1, 50, N_ECMWF_PERTURBED, dtype=int).tolist()
    if N_ECMWF_PERTURBED > 0
    else []
)

# ---- 雨雪判別 (気温×相対湿度) ----
# 量的予報技術資料 第19巻(平成25年度)の「地上相対湿度と地上気温の関係」図を
# 読み取った3本の赤線(右下がり、傾き約 -11 %/℃):
#   雨確率0.05: RH = 97.0  - 11*T
#   雨確率0.50: RH = 108.3 - 11*T
#   雨確率0.95: RH = 116.4 - 11*T
# 指標 s = RH + 11*T として、s と雨確率を折れ線で対応させる。
# 雪水量 = 期間内降水量 × (1 - 雨確率)
RH_T_SLOPE = 11.0
RAIN_S_PTS = [95.7, 97.0, 108.3, 116.4, 117.3]   # 両端は 0 / 1 までの外挿
RAIN_P_PTS = [0.00, 0.05, 0.50, 0.95, 1.00]
# 図の範囲外(高温側)では雨とみなす気温[℃]
RAIN_T_MAX = float(os.getenv("RAIN_T_MAX", "6.0"))

# 地上の湿度が無いため、等圧面(1000/925/850hPa)の気温・比湿・
# ジオポテンシャル高度を使い、各地点の標高へ内挿して相対湿度を計算する。
PRES_LEVELS = (1000, 925, 850)
LAPSE_RATE = 0.0065      # 範囲外の気温外挿 [K/m]
RD_OVER_G = 29.3         # Rd/g [m/K] (範囲外の気圧外挿用)

# 等圧面ファイル名(aigefs.tHHz.<名前>.fFFF.grib2)
NOAA_PRES_NAME = os.getenv("NOAA_PRES_NAME", "pres")

# 複数Range非対応サーバー用フォールバックで、近接レコードを
# 1回のRangeにまとめる最大の隙間[byte](等圧面のみ)
NOAA_MERGE_GAP = int(os.getenv("NOAA_MERGE_GAP", str(4 * 1024 * 1024)))

NDAYS = 10
DAY_STEP = int(os.getenv("DAY_STEP", "1"))
MAX_STEP = 264
STEPS = list(range(0, MAX_STEP + 1, 6))

# NOAA(AIGEFS/AIGFS)だけ予報時間を短くして取得量を減らす。
# 240h: 初期時刻06UTCなら翌日から9日分のJST暦日が揃う。
NOAA_MAX_STEP = int(os.getenv("NOAA_MAX_STEP", "264"))
NOAA_STEPS = list(range(0, NOAA_MAX_STEP + 1, 6))

JST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc
FMT = "%Y-%m-%dT%H:%M:%SZ"

NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"

N_WORKERS = int(os.getenv("N_WORKERS", "4"))

# NOMADSは約120req/分を超えると302でHTMLへ飛ばす → 0.6秒間隔(約100req/分)
NOAA_MIN_INTERVAL = float(os.getenv("NOAA_MIN_INTERVAL", "0.6"))

# この秒数を超えたらNOAA取得を打ち切る(キャッシュ保存のため)
NOAA_DEADLINE_SEC = float(os.getenv("NOAA_DEADLINE_SEC", "2600"))

CACHE_TTL_HOURS = 48

os.makedirs(CACHE_DIR, exist_ok=True)


# ============================================================
# 都市
# ============================================================

CITIES = {
    "前橋": (36.391, 139.061),
    "宇都宮": (36.566, 139.884),
    "水戸": (36.342, 140.447),
    "さいたま": (35.862, 139.646),
    "東京": (35.690, 139.750),
    "横浜": (35.444, 139.638),
    "千葉": (35.607, 140.106),
    "所沢": (35.799, 139.469),
    "富士河口湖町": (35.512, 138.764),
}

NAMES = list(CITIES)

# 各地点の標高[m]
CITY_ELEV = {
    "前橋": 110,
    "宇都宮": 119,
    "水戸": 29,
    "さいたま": 8,
    "東京": 25,
    "横浜": 39,
    "千葉": 3,
    "所沢": 119,
    "富士河口湖町": 860,
}

ELEV = np.array([CITY_ELEV[c] for c in NAMES], dtype=float)

LN_P = np.log(np.array(PRES_LEVELS, dtype=float) * 100.0)


# ============================================================
# ログ・統計
# ============================================================

START_TIME = time.monotonic()

STATS = {
    "hit": 0,
    "miss": 0,
    "invalid": 0,
    "download_bytes": 0,
    "cached_bytes": 0,
    "interp_total": 0,
    "interp_extrap": 0,
}

STATS_LOCK = threading.Lock()


def log(message):
    elapsed = time.monotonic() - START_TIME
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


def show_stats():
    with STATS_LOCK:
        hit = STATS["hit"]
        miss = STATS["miss"]
        invalid = STATS["invalid"]
        downloaded = STATS["download_bytes"]
        cached = STATS["cached_bytes"]

    total = hit + miss
    rate = 100 * hit / total if total else 0

    log("========== CACHE SUMMARY ==========")
    log(f"Cache hit : {hit}/{total} ({rate:.1f}%)")
    log(f"Invalid   : {invalid}")
    log(f"Downloaded: {downloaded / 1024**2:.1f} MB")
    log(f"Cache read: {cached / 1024**2:.1f} MB")
    it = STATS["interp_total"]
    ie = STATS["interp_extrap"]
    if it:
        log(f"Level extrapolation: {ie}/{it} ({100 * ie / it:.1f}%)")
    log("===================================")


# ============================================================
# HTTP
# ============================================================

S = requests.Session()

retry = Retry(
    total=4,
    connect=4,
    read=2,
    backoff_factor=1.5,
    status_forcelist=[500, 502, 504],
    allowed_methods=["GET", "HEAD"]
)

adapter = HTTPAdapter(
    max_retries=retry,
    pool_connections=32,
    pool_maxsize=32
)

S.mount("https://", adapter)

S.headers.update({"User-Agent": "KantoSnowChecker/1.0"})


# ============================================================
# NOMADS共通リクエスト (全スレッド共通のレートリミッタ)
# ============================================================

_rl_lock = threading.Lock()
_rl_next = 0.0


def nomads_request(method, url, **kw):
    """
    - 全スレッドで NOAA_MIN_INTERVAL 秒間隔に制限
    - 302/429/503/403 は「制限中」と判断し、全スレッドを止めて待つ
    - 正常なファイルはリダイレクトされないので allow_redirects=False
    """

    global _rl_next

    for attempt in range(6):

        with _rl_lock:
            now = time.monotonic()
            wait = max(0.0, _rl_next - now)
            _rl_next = max(now, _rl_next) + NOAA_MIN_INTERVAL

        if wait:
            time.sleep(wait)

        r = S.request(
            method,
            url,
            allow_redirects=False,
            **kw
        )

        if r.status_code in (200, 206, 404):
            return r

        if r.status_code in (301, 302, 303, 307, 308, 403, 429, 503):

            pause = min(90, 10 * 2 ** attempt)

            log(
                f"[NOAA] throttled HTTP {r.status_code}, "
                f"pause {pause}s ({url.split('/')[-1]})"
            )

            with _rl_lock:
                _rl_next = max(_rl_next, time.monotonic() + pause)

            continue

        return r

    raise RuntimeError(f"NOMADS throttled too long: {url}")


# ============================================================
# GRIBメッセージ分割・検証
# ============================================================

def grib_messages(data):
    """GRIB1 / GRIB2のメッセージを分割し、構造を検証する。"""

    pos = 0
    total = len(data)

    while pos < total:

        remaining = total - pos

        if remaining < 8:
            raise ValueError(
                f"GRIB header truncated: pos={pos}, remaining={remaining}"
            )

        if data[pos:pos + 4] != b"GRIB":
            raise ValueError(
                f"Invalid GRIB magic: pos={pos}, "
                f"header={data[pos:pos + 16].hex()}"
            )

        edition = data[pos + 7]

        if edition == 2:

            if remaining < 16:
                raise ValueError("GRIB2 header truncated")

            n = int.from_bytes(data[pos + 8:pos + 16], "big")
            minimum = 20

        elif edition == 1:

            n = int.from_bytes(data[pos + 4:pos + 7], "big")
            minimum = 12

        else:
            raise ValueError(f"Unsupported GRIB edition: {edition}")

        if n < minimum or pos + n > total:
            raise ValueError(
                "Invalid GRIB message length: "
                f"pos={pos}, edition={edition}, message_length={n}, "
                f"data_length={total}, remaining={remaining}"
            )

        msg = data[pos:pos + n]

        if msg[-4:] != b"7777":
            raise ValueError(f"Invalid GRIB trailer at pos={pos}")

        yield msg

        pos += n


def validate_grib(data):
    """全メッセージをecCodesで検証する。"""

    count = 0

    for msg in grib_messages(data):

        gid = eccodes.codes_new_from_message(msg)

        try:
            pass
        finally:
            eccodes.codes_release(gid)

        count += 1

    if count == 0:
        raise ValueError("No GRIB messages found")

    return count


# ============================================================
# GRIBキャッシュ
# ============================================================

def cache_path(key):

    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()

    return os.path.join(CACHE_DIR, digest + ".grib")


def mark_dirty():

    try:
        with open(DIRTY_FLAG, "w") as f:
            f.write("1")
    except OSError:
        pass


def cached_get(key, producer):
    """
    キャッシュがあれば検証して再利用。
    壊れたキャッシュは削除して再取得。
    新しいデータも保存前にGRIB検証する。
    """

    path = cache_path(key)

    if os.path.isfile(path) and os.path.getsize(path) > 0:

        try:

            with open(path, "rb") as f:
                data = f.read()

            validate_grib(data)

            os.utime(path, None)

            with STATS_LOCK:
                STATS["hit"] += 1
                STATS["cached_bytes"] += len(data)

            return data

        except Exception as e:

            log(
                f"[CACHE] Invalid cache: "
                f"{os.path.basename(path)} {e!r}"
            )

            with STATS_LOCK:
                STATS["invalid"] += 1

            try:
                os.remove(path)
            except OSError:
                pass

    data = producer()

    if not data:
        raise RuntimeError(f"Empty GRIB: {key}")

    validate_grib(data)

    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")

    try:

        with os.fdopen(fd, "wb") as f:
            f.write(data)

        os.replace(tmp, path)

    finally:

        if os.path.exists(tmp):
            os.remove(tmp)

    mark_dirty()

    with STATS_LOCK:
        STATS["miss"] += 1
        STATS["download_bytes"] += len(data)

    return data


def prune_cache():

    now = time.time()
    limit = CACHE_TTL_HOURS * 3600
    removed = 0

    for name in os.listdir(CACHE_DIR):

        path = os.path.join(CACHE_DIR, name)

        try:

            if now - os.path.getmtime(path) > limit:
                os.remove(path)
                removed += 1

        except OSError:
            pass

    if removed:
        mark_dirty()

    log(f"Cache cleanup: {removed} old files removed")


# ============================================================
# GRIB読み出し
# ============================================================

_grid = {}


def _weights(gid):

    def _g(name):
        try:
            return eccodes.codes_get(gid, name)
        except Exception:
            return None

    # 同じ1440x721でも経度の始点・走査方向がモデルで異なるため、
    # 格子の幾何情報をすべてキーに含める
    key = (
        _g("gridType"),
        _g("Ni"),
        _g("Nj"),
        _g("latitudeOfFirstGridPointInDegrees"),
        _g("longitudeOfFirstGridPointInDegrees"),
        _g("latitudeOfLastGridPointInDegrees"),
        _g("longitudeOfLastGridPointInDegrees"),
        _g("iScansNegatively"),
        _g("jScansPositively"),
        _g("jPointsAreConsecutive"),
    )

    if key not in _grid:

        ws = []

        for lat, lon in CITIES.values():

            nearest = eccodes.codes_grib_find_nearest(
                gid,
                lat,
                lon % 360,
                npoints=4
            )

            d = 1 / np.maximum([x.distance for x in nearest], 1e-3)

            ws.append((
                np.array([x.index for x in nearest]),
                d / d.sum()
            ))

        _grid[key] = ws

    return _grid[key]


def decode(data):
    """
    GRIB bytes -> [(member, var, start, end, 地点配列)]

    var:
      t  = 2m気温[K]
      p  = 降水量[mm]
      sf = 降雪水当量[mm]
    """

    out = []

    for msg in grib_messages(data):

        gid = eccodes.codes_new_from_message(msg)

        try:

            sn = eccodes.codes_get(gid, "shortName")

            try:
                level_type = eccodes.codes_get(gid, "typeOfLevel")
            except Exception:
                level_type = ""

            gp = False

            if level_type == "isobaricInhPa":

                # 等圧面: 気温 t / 比湿 q / ジオポテンシャル高度 h
                try:
                    pcat = eccodes.codes_get(gid, "parameterCategory")
                    pnum = eccodes.codes_get(gid, "parameterNumber")
                except Exception:
                    pcat = pnum = None

                kind = {
                    (0, 0): "t",
                    (1, 0): "q",
                    (3, 5): "h",
                }.get((pcat, pnum))

                if kind is None and (pcat, pnum) == (3, 4):
                    kind, gp = "h", True        # geopotential [m2/s2]

                if kind is None:

                    kind = {"t": "t", "q": "q", "gh": "h"}.get(sn)

                    if kind is None and sn == "z":
                        kind, gp = "h", True

                level = eccodes.codes_get(gid, "level")

                if kind is None or level not in PRES_LEVELS:
                    continue

                var = f"{kind}{level}"

            else:

                if sn == "unknown" or sn.isdigit():

                    category = eccodes.codes_get(gid, "parameterCategory")
                    number = eccodes.codes_get(gid, "parameterNumber")

                    sn = {
                        (0, 0): "2t",
                        (1, 8): "tp",
                    }.get((category, number), sn)

                var = {
                    "2t": "t",
                    "tp": "p",
                    "sf": "sf",
                }.get(sn)

            if not var:
                continue

            try:
                mem = eccodes.codes_get(gid, "number")
            except Exception:
                mem = 0

            values = eccodes.codes_get_values(gid)

            arr = np.array([
                (values[index] * weights).sum()
                for index, weights in _weights(gid)
            ])

            units = eccodes.codes_get(gid, "units")

            if var in ("p", "sf") and units == "m":
                arr *= 1000

            if gp:
                arr = arr / 9.80665

            out.append((
                mem,
                var,
                eccodes.codes_get(gid, "startStep"),
                eccodes.codes_get(gid, "endStep"),
                arr
            ))

        finally:

            eccodes.codes_release(gid)

    return out


# ============================================================
# 日別集計
# ============================================================

def by_day(init, T, SW):

    d = {}

    for e, s in SW.items():

        date = (init + dt.timedelta(hours=e)).astimezone(JST).date()

        d.setdefault(date, {"s": {}, "t": {}})["s"][e] = s

    for e, t in T.items():

        if e <= 0:
            continue

        date = (init + dt.timedelta(hours=e)).astimezone(JST).date()

        d.setdefault(date, {"s": {}, "t": {}})["t"][e] = t

    return {

        k: (
            sum(v["s"].values()),
            np.min(list(v["t"].values()), axis=0) - 273.15
        )

        for k, v in sorted(d.items())

        if len(v["s"]) == 4 and len(v["t"]) == 4
    }


def rain_prob(t_c, rh):
    """気温[℃]・相対湿度[%]から雨確率(0〜1)を返す。"""

    rh = np.clip(rh, 0.0, 100.0)

    s = rh + RH_T_SLOPE * t_c

    p = np.interp(s, RAIN_S_PTS, RAIN_P_PTS)

    return np.where(t_c >= RAIN_T_MAX, 1.0, p)


def spfh_to_rh(q, t_k, p_pa):
    """比湿[kg/kg]・気温[K]・気圧[Pa]から相対湿度[%] (水面に対する飽和)。"""

    q = np.maximum(q, 0.0)

    e = q * p_pa / (0.622 + 0.378 * q)

    tc = t_k - 273.15

    es = 611.2 * np.exp(17.62 * tc / (243.12 + tc))

    return np.clip(100.0 * e / es, 0.0, 100.0)


def station_state(zs, hs, ts, qs):
    """
    等圧面(PRES_LEVELS順)のジオポテンシャル高度hs[m]・気温ts[K]・比湿qs
    から、標高zs[m]における気温・比湿・気圧[Pa]を求める。

    - 範囲内: 高度で線形内挿(気圧は対数気圧で内挿)
    - 範囲外: 気温は気温減率、気圧は静水圧で外挿、比湿は端の値
    戻り値: (T[K], q, p[Pa], 外挿したか)
    """

    order = np.argsort(hs)

    h = hs[order]
    t = ts[order]
    q = qs[order]
    lnp = LN_P[order]

    if zs < h[0] or zs > h[-1]:

        k = 0 if zs < h[0] else -1

        dz = zs - h[k]

        tt = t[k] - LAPSE_RATE * dz

        pp = np.exp(lnp[k] - dz / (RD_OVER_G * t[k]))

        return tt, q[k], pp, True

    return (
        np.interp(zs, h, t),
        np.interp(zs, h, q),
        float(np.exp(np.interp(zs, h, lnp))),
        False
    )


def noaa_daily(init, bufs):
    """
    日最低気温は sfc の2m気温。
    雨雪判別は、1000/925/850hPaの気温・比湿・ジオポテンシャル高度を
    各地点の標高へ内挿し、その高さの気温・相対湿度から
    6時間窓(始点・終点の平均)で雨確率を計算する。
        雪水量 = 6時間降水量 × (1 - 雨確率)
    """

    T, P = {}, {}

    names = [f"{k}{lv}" for k in ("t", "q", "h") for lv in PRES_LEVELS]

    PL = {n: {} for n in names}

    for b in bufs:

        for _, var, a, e, arr in decode(b):

            if var == "t":
                T[e] = arr

            elif var == "p" and e - a == 6:
                P[e] = (a, arr)

            elif var in PL:
                PL[var][e] = arr

    common = sorted(set.intersection(*[set(PL[n]) for n in names]))

    n_city = len(NAMES)

    TLV, HLV = {}, {}

    n_total = 0
    n_extrap = 0

    for e in common:

        Hh = np.stack([PL[f"h{lv}"][e] for lv in PRES_LEVELS])
        Tt = np.stack([PL[f"t{lv}"][e] for lv in PRES_LEVELS])
        Qq = np.stack([PL[f"q{lv}"][e] for lv in PRES_LEVELS])

        t_out = np.empty(n_city)
        q_out = np.empty(n_city)
        p_out = np.empty(n_city)

        for i in range(n_city):

            tt, qq, pp, ex = station_state(
                ELEV[i], Hh[:, i], Tt[:, i], Qq[:, i]
            )

            t_out[i] = tt
            q_out[i] = qq
            p_out[i] = pp

            n_total += 1
            n_extrap += int(ex)

        TLV[e] = t_out
        HLV[e] = spfh_to_rh(q_out, t_out, p_out)

    with STATS_LOCK:
        STATS["interp_total"] += n_total
        STATS["interp_extrap"] += n_extrap

    SW = {}

    for e, (a, p) in P.items():

        if a in TLV and e in TLV:

            t_mean = 0.5 * (TLV[a] + TLV[e]) - 273.15

            rh_mean = 0.5 * (HLV[a] + HLV[e])

            SW[e] = p * (1.0 - rain_prob(t_mean, rh_mean))

    if not SW:
        raise RuntimeError(
            "NOAA: 雪水量を計算できません "
            f"(等圧面データ steps={len(common)}, APCP窓={len(P)})"
        )

    return by_day(init, T, SW)


def ecmwf_daily(init, msgs):

    T, C = {}, {}

    for _, var, _, e, arr in msgs:

        if var == "t":
            T[e] = arr
        else:
            C[e] = arr

    SW = {

        e: np.maximum(C[e] - C[e - 6], 0)

        for e in C

        if e - 6 in C
    }

    return by_day(init, T, SW)


# ============================================================
# NOAA (NOMADS)
# ============================================================

def noaa_url(init, f, mem=None, kind="sfc"):

    ymd = init.strftime("%Y%m%d")
    hh = init.strftime("%H")

    name = "sfc" if kind == "sfc" else NOAA_PRES_NAME

    if mem is None:

        return (
            f"{NOMADS}/aigfs/prod/aigfs.{ymd}/{hh}/"
            f"model/atmos/grib2/aigfs.t{hh}z.{name}.f{f:03d}.grib2"
        )

    return (
        f"{NOMADS}/aigefs/prod/aigefs.{ymd}/{hh}/mem{mem:03d}/"
        f"model/atmos/grib2/aigefs.t{hh}z.{name}.f{f:03d}.grib2"
    )


def noaa_urls(init, mem=None):
    """各ステップについて sfc と 等圧面 の (url, kind) を返す。"""

    return [
        (noaa_url(init, f, mem, kind), kind)
        for f in NOAA_STEPS
        for kind in ("sfc", "pres")
    ]


_multi_range = {"ok": None}   # None=未判定 / True=対応 / False=非対応


def parse_multipart(resp, ranges):
    """
    multipart/byteranges の応答を解析し、要求したranges順のbytesのリストを返す。
    形式や範囲が想定と違えば ValueError。
    """

    ctype = resp.headers.get("Content-Type", "")

    m = re.search(r'boundary="?([^";]+)"?', ctype)

    if not m:
        raise ValueError(f"no multipart boundary: {ctype}")

    delim = b"--" + m.group(1).encode()

    parts = []

    for part in resp.content.split(delim)[1:]:

        if part.startswith(b"--"):
            break

        if part.startswith(b"\r\n"):
            part = part[2:]

        head, sep, body = part.partition(b"\r\n\r\n")

        if not sep:
            raise ValueError("bad multipart part")

        if body.endswith(b"\r\n"):
            body = body[:-2]

        mm = re.search(
            rb"Content-Range:\s*bytes\s+(\d+)-(\d+)/",
            head,
            re.I
        )

        if not mm:
            raise ValueError("part without Content-Range")

        start = int(mm.group(1))
        end = int(mm.group(2))

        if len(body) != end - start + 1:
            raise ValueError("part size mismatch")

        parts.append((start, end, body))

    if len(parts) != len(ranges):
        raise ValueError(
            f"part count {len(parts)} != requested {len(ranges)}"
        )

    out = []

    for (ps, pe, body), (rs, re_) in zip(parts, ranges):

        if ps != rs or (re_ is not None and pe != re_):
            raise ValueError("part range mismatch")

        out.append(body)

    return out


def noaa_get(url, kind="sfc"):
    """
    .idxから必要レコードだけ取得する。

    sfc : TMP(2 m above ground) と APCP(surface)
    pres: TMP / SPFH / HGT の 1000mb, 925mb, 850mb

    1ファイル = idx 1回 + 複数Range 1回 が基本。
    複数Rangeが使えない場合は、近接レコードをまとめた単一Rangeで
    取得する(余分な等圧面はdecodeで無視される)。
    失敗時はフル取得せず例外にする(制限中のフル取得は逆効果のため)。
    """

    levels = {f"{lv} mb" for lv in PRES_LEVELS}

    def wanted(line):

        if len(line) < 5:
            return False

        if kind == "sfc":
            return (
                (line[3] == "TMP" and line[4] == "2 m above ground")
                or (line[3] == "APCP" and line[4] == "surface")
            )

        return line[3] in ("TMP", "SPFH", "HGT") and line[4] in levels

    def build_ranges(lines, gap):

        ranges = []

        for i, line in enumerate(lines):

            if not wanted(line):
                continue

            start = int(line[1])

            end = (
                int(lines[i + 1][1]) - 1
                if i + 1 < len(lines)
                else None
            )

            if (
                ranges
                and ranges[-1][1] is not None
                and start - ranges[-1][1] - 1 <= gap
            ):
                ranges[-1][1] = end
            else:
                ranges.append([start, end])

        return ranges

    def fetch_multi(ranges):

        spec = ",".join(
            f"{a}-{'' if b is None else b}" for a, b in ranges
        )

        g = nomads_request(
            "GET",
            url,
            headers={
                "Range": f"bytes={spec}",
                "Accept-Encoding": "identity",
            },
            timeout=(30, 240),
            stream=True
        )

        try:

            # 206以外(Range無視の200など)は本体を読まずに破棄する
            if g.status_code != 206:
                raise RuntimeError(f"multi-range HTTP {g.status_code}")

            return b"".join(parse_multipart(g, ranges))

        finally:

            g.close()

    def fetch_single(ranges):

        chunks = []

        for start, end in ranges:

            rv = (
                f"bytes={start}-{end}"
                if end is not None
                else f"bytes={start}-"
            )

            g = nomads_request(
                "GET",
                url,
                headers={
                    "Range": rv,
                    "Accept-Encoding": "identity",
                },
                timeout=(30, 180)
            )

            if g.status_code != 206:
                raise RuntimeError(f"Range HTTP {g.status_code}: {url}")

            if not g.content.startswith(b"GRIB"):
                raise RuntimeError(f"Range response is not GRIB: {url}")

            if end is not None and len(g.content) != end - start + 1:
                raise RuntimeError(
                    f"Range size mismatch: {len(g.content)} "
                    f"!= {end - start + 1}: {url}"
                )

            chunks.append(g.content)

        return b"".join(chunks)

    def download():

        if time.monotonic() - START_TIME > NOAA_DEADLINE_SEC:
            raise RuntimeError("NOAA soft deadline reached")

        r = nomads_request("GET", url + ".idx", timeout=(20, 60))

        if r.status_code != 200:
            raise RuntimeError(f"idx HTTP {r.status_code}: {url}")

        lines = [
            line.split(":")
            for line in r.text.splitlines()
            if line.strip()
        ]

        exact = build_ranges(lines, 0)

        if not exact:

            sample = sorted({
                f"{l[3]}:{l[4]}"
                for l in lines
                if len(l) >= 5
            })[:40]

            raise RuntimeError(
                f"必要レコードがidxにありません ({kind}): {url} "
                f"idx例={sample}"
            )

        data = None

        if len(exact) > 1 and _multi_range["ok"] is not False:

            try:

                data = fetch_multi(exact)

                validate_grib(data)

                if _multi_range["ok"] is None:
                    log("[NOAA] multi-range supported")

                _multi_range["ok"] = True

            except Exception as e:

                data = None

                if _multi_range["ok"] is None:

                    _multi_range["ok"] = False

                    log(
                        f"[NOAA] multi-range unsupported ({e!r}); "
                        "using single ranges"
                    )

                else:

                    log(f"[NOAA] multi-range failed once: {e!r}")

        if data is None:

            gap = 0 if kind == "sfc" else NOAA_MERGE_GAP

            data = fetch_single(build_ranges(lines, gap))

        validate_grib(data)

        return data

    # sfcは従来(TMP/APCPのみ)と同じ内容なので旧キャッシュキーを再利用
    prefix = "NOAA:" if kind == "sfc" else "NOAA-pres2:"

    return cached_get(prefix + url, download)


def noaa_latest():
    """
    最初と最後のメンバーのf264が揃っている最新サイクルを返す。
    (全メンバーをHEADするとレート制限を無駄に消費するため)
    """

    now = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0)

    base = now.replace(hour=now.hour // 6 * 6)

    check_members = sorted({NOAA_MEMBERS[0], NOAA_MEMBERS[-1]})

    for k in range(8):

        init = base - dt.timedelta(hours=6 * k)

        codes = []

        for m in check_members:

            try:

                codes.append(
                    nomads_request(
                        "HEAD",
                        noaa_url(init, NOAA_MAX_STEP, m),
                        timeout=(15, 30)
                    ).status_code
                )

            except (requests.RequestException, RuntimeError):

                codes.append(-1)

        log(f"[NOAA] check {init:%Y-%m-%d %H UTC}: {codes}")

        if all(c == 200 for c in codes):
            return init

    return None


def fetch_noaa_many(items, label):

    results = [None] * len(items)

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:

        futures = {
            ex.submit(noaa_get, url, kind): i
            for i, (url, kind) in enumerate(items)
        }

        done = 0
        total_bytes = 0

        try:

            for future in as_completed(futures):

                i = futures[future]

                data = future.result()

                results[i] = data

                done += 1
                total_bytes += len(data)

                if done % 30 == 0 or done == len(items):

                    log(
                        f"[{label}] {done}/{len(items)} "
                        f"({done / len(items) * 100:.1f}%) "
                        f"{total_bytes / 1024**2:.1f} MB"
                    )

        except Exception:

            for f in futures:
                f.cancel()

            raise

    return results


def run_noaa(init):

    log(f"[NOAA] Start: {init:%Y-%m-%d %H UTC}")

    ens = []

    for j, m in enumerate(NOAA_MEMBERS, 1):

        t0 = time.monotonic()

        log(f"[NOAA] Member {j}/{len(NOAA_MEMBERS)} mem{m:03d}")

        bufs = fetch_noaa_many(noaa_urls(init, m), f"NOAA mem{m:03d}")

        ens.append(noaa_daily(init, bufs))

        log(
            f"[NOAA] mem{m:03d} completed "
            f"in {time.monotonic() - t0:.1f}s"
        )

    if len(ens) != N_NOAA_MEMBERS:
        raise RuntimeError(
            f"AIGEFS member count mismatch: {len(ens)} != {N_NOAA_MEMBERS}"
        )

    master = None

    try:

        log("[NOAA] AIGFS master start")

        bufs = fetch_noaa_many(noaa_urls(init), "NOAA master")

        master = noaa_daily(init, bufs)

    except Exception as e:

        log(f"[NOAA] AIGFS master skipped: {e!r}")

    log(f"[NOAA] Completed: {len(ens)} members")

    return ens, master


# ============================================================
# ECMWF
# ============================================================

def ecmwf_client():

    from ecmwf.opendata import Client

    return Client(source=os.getenv("ECMWF_SOURCE", "ecmwf"))


def ecmwf_latest():

    t = ecmwf_client().latest(
        model="aifs-ens",
        stream="enfo",
        type="pf",
        step=MAX_STEP,
        param="2t"
    )

    return t.replace(tzinfo=UTC)


def run_ecmwf(init):

    cl = ecmwf_client()

    def fetch(label, **kw):

        key = json.dumps(
            {
                "init": init.strftime(FMT),
                "source": os.getenv("ECMWF_SOURCE", "ecmwf"),
                "kw": kw,
                "steps": STEPS,
                "param": ["2t", "sf"]
            },
            sort_keys=True
        )

        def download():

            with tempfile.TemporaryDirectory() as d:

                p = os.path.join(d, "x.grib2")

                cl.retrieve(
                    date=init.strftime("%Y%m%d"),
                    time=init.hour,
                    step=STEPS,
                    param=["2t", "sf"],
                    target=p,
                    **kw
                )

                with open(p, "rb") as f:
                    return f.read()

        t0 = time.monotonic()

        data = cached_get("ECMWF:" + key, download)

        log(
            f"[ECMWF] {label}: {len(data) / 1024**2:.1f} MB "
            f"({time.monotonic() - t0:.1f}s)"
        )

        return decode(data)

    def group(msgs):

        g = {}

        for m in msgs:
            g.setdefault(m[0], []).append(m)

        return [ecmwf_daily(init, v) for _, v in sorted(g.items())]

    log(f"[ECMWF] Start: {init:%Y-%m-%d %H UTC}")

    ens = []

    log("[ECMWF] Control forecast")

    control = group(
        fetch(
            "control",
            model="aifs-ens",
            stream="enfo",
            type="cf"
        )
    )

    if len(control) != 1:
        raise RuntimeError(
            f"Expected 1 control member, got {len(control)}"
        )

    ens.extend(control)

    for i in range(0, len(ECMWF_MEMBERS), 5):

        nums = ECMWF_MEMBERS[i:i + 5]

        log(
            f"[ECMWF] Perturbed {i + 1}-{i + len(nums)}"
            f"/{len(ECMWF_MEMBERS)} {nums}"
        )

        members = group(
            fetch(
                f"perturbed {nums}",
                model="aifs-ens",
                stream="enfo",
                type="pf",
                number=nums
            )
        )

        ens.extend(members)

    log(f"[ECMWF] AIFS-ENS: {len(ens)} members")

    if len(ens) != N_ECMWF_MEMBERS:
        raise RuntimeError(
            f"AIFS-ENS member count mismatch: {len(ens)} != {N_ECMWF_MEMBERS}"
        )

    master = None

    try:

        log("[ECMWF] AIFS-single start")

        single = group(
            fetch(
                "AIFS-single",
                model="aifs-single",
                stream="oper",
                type="fc"
            )
        )

        if not single:
            raise RuntimeError("AIFS-single returned no members")

        master = single[0]

    except Exception as e:

        log(f"[ECMWF] AIFS-single skipped: {e!r}")

    log("[ECMWF] Completed")

    return ens, master


# ============================================================
# JSON
# ============================================================

def pack(model_id, label, init, ens, master):

    if not ens:
        raise ValueError("No ensemble members")

    dates = sorted(
        set.intersection(*[set(m) for m in ens])
    )[::DAY_STEP][:NDAYS]

    if not dates:
        raise ValueError("No common forecast dates among ensemble members")

    def r(a, n):

        return [
            None if not np.isfinite(x) else round(float(x), n)
            for x in a
        ]

    ensd = {

        c: {

            "tmin": [
                r([m[d][1][i] for m in ens], 1)
                for d in dates
            ],

            "swe": [
                r([m[d][0][i] for m in ens], 2)
                for d in dates
            ]
        }

        for i, c in enumerate(NAMES)
    }

    ms = None

    if master:

        def g(d, k, i):
            return master[d][k][i] if d in master else np.nan

        # master は日ごとに1値(日ごとに1要素のリスト)
        ms = {

            c: {

                "tmin": [g(d, 1, i) for d in dates],

                "swe": [g(d, 0, i) for d in dates]
            }

            for i, c in enumerate(NAMES)
        }

        ms = {
            c: {
                "tmin": [
                    None if not np.isfinite(x) else round(float(x), 1)
                    for x in v["tmin"]
                ],
                "swe": [
                    None if not np.isfinite(x) else round(float(x), 2)
                    for x in v["swe"]
                ],
            }
            for c, v in ms.items()
        }

    dates_json = [d.isoformat() for d in dates]

    def fingerprint(payload):

        return hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False
            ).encode("utf-8")
        ).hexdigest()[:16]

    ens_hash = fingerprint({"dates": dates_json, "ens": ensd})

    master_hash = (
        fingerprint({"dates": dates_json, "master": ms})
        if ms is not None
        else None
    )

    data_hash = fingerprint({
        "dates": dates_json,
        "ens_hash": ens_hash,
        "master_hash": master_hash,
    })

    model_names = {
        "aigefs": {"ensemble": "AIGEFS", "deterministic": "AIGFS"},
        "aifs": {"ensemble": "AIFS-ENS", "deterministic": "AIFS-single"},
    }

    names = model_names.get(model_id, {})

    return {
        "schema": SCHEMA_VERSION,
        "model_id": model_id,
        "label": label,
        "ensemble_label": names.get("ensemble", label),
        "master_label": names.get("deterministic", "Deterministic"),
        "data_hash": data_hash,
        "ens_hash": ens_hash,
        "master_hash": master_hash,
        "init": init.strftime(FMT),
        "dates": dates_json,
        "members": len(ens),
        "master": ms,
        "ens": ensd
    }


# ============================================================
# MAIN
# ============================================================

def main():

    log("========== UPDATE START ==========")

    log(f"NOAA members: {NOAA_MEMBERS} (total={N_NOAA_MEMBERS})")
    log(f"ECMWF total members: {N_ECMWF_MEMBERS}")
    log(f"ECMWF Perturbed: {ECMWF_MEMBERS}")
    log(f"Forecast: 0-{MAX_STEP}h / 6h")
    log(f"NOAA workers: {N_WORKERS}, interval: {NOAA_MIN_INTERVAL}s, "
        f"deadline: {NOAA_DEADLINE_SEC}s")
    log(f"Cities: {len(CITIES)}")

    prune_cache()

    if os.path.exists(OUT):

        with open(OUT, encoding="utf-8") as f:
            state = json.load(f)

    else:

        state = {"models": {}}

    state.setdefault("models", {})

    changed = False

    # AIFSはキャッシュ済みなら速いので先に実行し、
    # 時間のかかるAIGEFSを後ろにする(タイムアウトで道連れにしない)
    jobs = [
        ("aifs", "AIFS-ENS", ecmwf_latest, run_ecmwf, N_ECMWF_MEMBERS),
        ("aigefs", "AIGEFS (ENS)", noaa_latest, run_noaa, N_NOAA_MEMBERS),
    ]

    for key, label, latest, run, expected_members in jobs:

        t0 = time.monotonic()

        try:

            log(f"========== {label} ==========")

            init = latest()

            if not init:
                log(f"[{key}] No available forecast")
                continue

            old_model = state["models"].get(key, {})

            init_str = init.strftime(FMT)

            log(f"[{key}] Latest init: {init:%Y-%m-%d %H UTC}")
            log(f"[{key}] Existing members: {old_model.get('members')}")
            log(f"[{key}] Expected members: {expected_members}")

            if (
                init_str == old_model.get("init")
                and old_model.get("members") == expected_members
                and old_model.get("model_id") == key
                and old_model.get("schema") == SCHEMA_VERSION
                and bool(old_model.get("data_hash"))
            ):

                log(f"[{key}] Already up to date. Skip.")
                continue

            log(f"[{key}] Update required. Downloading...")

            ens, master = run(init)

            if len(ens) != expected_members:
                raise RuntimeError(
                    f"Unexpected member count: "
                    f"{len(ens)} != {expected_members}"
                )

            new_model = pack(key, label, init, ens, master)

            for other_key, other_model in state["models"].items():

                if other_key == key:
                    continue

                if (
                    new_model.get("ens_hash")
                    and other_model.get("ens_hash") == new_model["ens_hash"]
                ):
                    log(
                        f"[WARNING] {key} and {other_key} have identical "
                        f"ensemble payloads (ens_hash={new_model['ens_hash']})"
                    )

            log(f"[{key}] data_hash={new_model['data_hash']}")

            state["models"][key] = new_model

            changed = True

            # 1モデル成功ごとに書き出せるよう、フラグだけ立てて続行
            log(f"[{key}] SUCCESS ({time.monotonic() - t0:.1f}s)")

        except Exception as e:

            log(f"[{key}] FAILED: {e!r}")

    if changed:

        state["generated"] = dt.datetime.now(UTC).strftime(FMT)

        state["cities"] = NAMES

        # モデル順を固定 (AIGEFS, AIFS-ENS の順でタブ表示)
        order = ["aigefs", "aifs"]

        state["models"] = {
            k: state["models"][k]
            for k in order
            if k in state["models"]
        } | {
            k: v
            for k, v in state["models"].items()
            if k not in order
        }

        os.makedirs(os.path.dirname(OUT), exist_ok=True)

        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(OUT), suffix=".tmp")

        try:

            with os.fdopen(fd, "w", encoding="utf-8") as f:

                json.dump(
                    state,
                    f,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False
                )

            os.replace(tmp, OUT)

        finally:

            if os.path.exists(tmp):
                os.remove(tmp)

        log(f"JSON updated: {OUT}")

    else:

        log("No model updated. JSON unchanged.")

    show_stats()

    log(f"TOTAL TIME: {time.monotonic() - START_TIME:.1f}s")

    log("========== UPDATE END ==========")


if __name__ == "__main__":

    main()
