#!/usr/bin/env python3
"""AI関東降雪チェッカー
NOAA(AIGFS/AIGEFS: NOMADS)・ECMWF(AIFS-single/AIFS-ENS)
GRIB検証 + 壊れたキャッシュ自動修復 + NOMADSレート制限対策
"""

import datetime as dt
import hashlib
import json
import os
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

SCHEMA_VERSION = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUT = os.path.join(BASE_DIR, "..", "docs", "data", "latest.json")

CACHE_DIR = os.getenv(
    "CACHE_DIR",
    os.path.join(BASE_DIR, "..", ".cache", "grib")
)

# 新規DLがあったときに作るフラグ(ワークフローのキャッシュ保存判定用)
DIRTY_FLAG = os.path.join(os.path.dirname(os.path.abspath(CACHE_DIR)), "dirty")

N_NOAA_MEMBERS = int(os.getenv("N_NOAA_MEMBERS", "30"))
N_ECMWF_MEMBERS = int(os.getenv("N_ECMWF_MEMBERS", "25"))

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

SNOW_T_C = 2.0
NDAYS = 10
DAY_STEP = int(os.getenv("DAY_STEP", "1"))
MAX_STEP = 264
STEPS = list(range(0, MAX_STEP + 1, 6))

JST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc
FMT = "%Y-%m-%dT%H:%M:%SZ"

NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"

N_WORKERS = int(os.getenv("N_WORKERS", "4"))

# NOMADSは約120req/分を超えると302でHTMLへ飛ばす → 0.6秒間隔(約100req/分)
NOAA_MIN_INTERVAL = float(os.getenv("NOAA_MIN_INTERVAL", "0.6"))

# この秒数を超えたらNOAA取得を打ち切る(キャッシュ保存のため)
NOAA_DEADLINE_SEC = float(os.getenv("NOAA_DEADLINE_SEC", "2500"))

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

        log(f"[GRID] {key}")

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

            if sn == "unknown" or sn.isdigit():

                category = eccodes.codes_get(gid, "parameterCategory")
                number = eccodes.codes_get(gid, "parameterNumber")

                sn = {
                    (0, 0): "2t",
                    (1, 8): "tp"
                }.get((category, number), sn)

            var = {
                "2t": "t",
                "tp": "p",
                "sf": "sf"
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


def noaa_daily(init, bufs):

    T, P = {}, {}

    for b in bufs:

        for _, var, a, e, arr in decode(b):

            if var == "t":
                T[e] = arr

            elif var == "p" and e - a == 6:
                P[e] = (a, arr)

    SW = {

        e: np.where(
            0.5 * (T[a] + T[e]) - 273.15 <= SNOW_T_C,
            p,
            0.0
        )

        for e, (a, p) in P.items()

        if a in T and e in T
    }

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

def noaa_url(init, f, mem=None):

    ymd = init.strftime("%Y%m%d")
    hh = init.strftime("%H")

    if mem is None:

        return (
            f"{NOMADS}/aigfs/prod/aigfs.{ymd}/{hh}/"
            f"model/atmos/grib2/aigfs.t{hh}z.sfc.f{f:03d}.grib2"
        )

    return (
        f"{NOMADS}/aigefs/prod/aigefs.{ymd}/{hh}/mem{mem:03d}/"
        f"model/atmos/grib2/aigefs.t{hh}z.sfc.f{f:03d}.grib2"
    )


def noaa_get(url):
    """
    .idxからTMP(2m)/APCP(surface)のみRange取得。
    隣接するレコードは1回のRangeにまとめる。
    失敗時はフル取得せず例外にする(制限中のフル取得は逆効果のため)。
    """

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

        ranges = []

        for i, line in enumerate(lines):

            if len(line) < 5:
                continue

            selected = (
                (line[3] == "TMP" and line[4] == "2 m above ground")
                or (line[3] == "APCP" and line[4] == "surface")
            )

            if not selected:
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
                and ranges[-1][1] + 1 == start
            ):
                ranges[-1][1] = end
            else:
                ranges.append([start, end])

        if not ranges:
            raise RuntimeError(f"No TMP/APCP in idx: {url}")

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
                raise RuntimeError(
                    f"Range HTTP {g.status_code}: {url}"
                )

            if not g.content.startswith(b"GRIB"):
                raise RuntimeError(f"Range response is not GRIB: {url}")

            if end is not None and len(g.content) != end - start + 1:
                raise RuntimeError(
                    f"Range size mismatch: {len(g.content)} "
                    f"!= {end - start + 1}: {url}"
                )

            chunks.append(g.content)

        data = b"".join(chunks)

        validate_grib(data)

        return data

    return cached_get("NOAA:" + url, download)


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
                        noaa_url(init, MAX_STEP, m),
                        timeout=(15, 30)
                    ).status_code
                )

            except (requests.RequestException, RuntimeError):

                codes.append(-1)

        log(f"[NOAA] check {init:%Y-%m-%d %H UTC}: {codes}")

        if all(c == 200 for c in codes):
            return init

    return None


def fetch_noaa_many(urls, label):

    results = [None] * len(urls)

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:

        futures = {
            ex.submit(noaa_get, url): i
            for i, url in enumerate(urls)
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

                if done % 15 == 0 or done == len(urls):

                    log(
                        f"[{label}] {done}/{len(urls)} "
                        f"({done / len(urls) * 100:.1f}%) "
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

        urls = [noaa_url(init, f, m) for f in STEPS]

        bufs = fetch_noaa_many(urls, f"NOAA mem{m:03d}")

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

        urls = [noaa_url(init, f) for f in STEPS]

        bufs = fetch_noaa_many(urls, "NOAA master")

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
