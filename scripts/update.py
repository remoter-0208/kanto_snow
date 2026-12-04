
#!/usr/bin/env python3
"""AI関東降雪チェッカー
NOAA(AIGFS/AIGEFS: NOMADS)・ECMWF(AIFS-single/AIFS-ENS)
GRIB検証 + 壊れたキャッシュ自動修復 + Rangeフォールバック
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUT = os.path.join(
    BASE_DIR, "..", "docs", "data", "latest.json"
)

CACHE_DIR = os.getenv(
    "CACHE_DIR",
    os.path.join(BASE_DIR, "..", ".cache", "grib")
)

# NOAA: 30メンバー
N_NOAA_MEMBERS = int(
    os.getenv("N_NOAA_MEMBERS", "30")
)

# ECMWF: Control込みの総メンバー数
N_ECMWF_MEMBERS = int(
    os.getenv("N_ECMWF_MEMBERS", "25")
)

if not 1 <= N_NOAA_MEMBERS <= 30:
    raise ValueError("N_NOAA_MEMBERS must be 1-30")

if not 1 <= N_ECMWF_MEMBERS <= 51:
    raise ValueError("N_ECMWF_MEMBERS must be 1-51")

# AIGEFS mem001-mem030
NOAA_MEMBERS = list(
    range(1, N_NOAA_MEMBERS + 1)
)

# AIFS-ENS:
# Control 1 + Perturbed (N_ECMWF_MEMBERS - 1)
N_ECMWF_PERTURBED = N_ECMWF_MEMBERS - 1

ECMWF_MEMBERS = (
    np.linspace(
        1, 50,
        N_ECMWF_PERTURBED,
        dtype=int
    ).tolist()
    if N_ECMWF_PERTURBED > 0
    else []
)

SNOW_T_C = 2.0

NDAYS = 10

DAY_STEP = int(
    os.getenv("DAY_STEP", "1")
)

MAX_STEP = 264

STEPS = list(
    range(0, MAX_STEP + 1, 6)
)

JST = dt.timezone(
    dt.timedelta(hours=9)
)

UTC = dt.timezone.utc

FMT = "%Y-%m-%dT%H:%M:%SZ"

NOMADS = (
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
)

N_WORKERS = int(
    os.getenv("N_WORKERS", "4")
)

CACHE_TTL_HOURS = 48

os.makedirs(
    CACHE_DIR,
    exist_ok=True
)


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

    print(
        f"[{elapsed:7.1f}s] {message}",
        flush=True
    )


def show_stats():

    with STATS_LOCK:

        hit = STATS["hit"]
        miss = STATS["miss"]
        invalid = STATS["invalid"]

        downloaded = STATS["download_bytes"]
        cached = STATS["cached_bytes"]

    total = hit + miss

    rate = (
        100 * hit / total
        if total
        else 0
    )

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
    status_forcelist=[
        429, 500, 502, 503, 504
    ],
    allowed_methods=[
        "GET", "HEAD"
    ]
)

adapter = HTTPAdapter(
    max_retries=retry,
    pool_connections=32,
    pool_maxsize=32
)

S.mount(
    "https://",
    adapter
)

S.headers.update({
    "User-Agent": "KantoSnowChecker/1.0"
})


# ============================================================
# GRIBメッセージ分割・検証
# ============================================================

def grib_messages(data):
    """
    GRIB1 / GRIB2のメッセージを分割する。

    GRIB2:
        全体長はbyte 8-15

    GRIB1:
        全体長はbyte 4-6

    不正なヘッダー・長さ・終端を検出する。
    """

    pos = 0
    total = len(data)

    while pos < total:

        remaining = total - pos

        if remaining < 8:

            raise ValueError(
                f"GRIB header truncated: "
                f"pos={pos}, remaining={remaining}"
            )

        if data[pos:pos + 4] != b"GRIB":

            raise ValueError(
                f"Invalid GRIB magic: "
                f"pos={pos}, "
                f"header={data[pos:pos + 16].hex()}"
            )

        edition = data[pos + 7]

        if edition == 2:

            if remaining < 16:
                raise ValueError(
                    "GRIB2 header truncated"
                )

            n = int.from_bytes(
                data[pos + 8:pos + 16],
                "big"
            )

            minimum = 20

        elif edition == 1:

            n = int.from_bytes(
                data[pos + 4:pos + 7],
                "big"
            )

            minimum = 12

        else:

            raise ValueError(
                f"Unsupported GRIB edition: {edition}"
            )

        if n < minimum or pos + n > total:

            raise ValueError(
                "Invalid GRIB message length: "
                f"pos={pos}, "
                f"edition={edition}, "
                f"message_length={n}, "
                f"data_length={total}, "
                f"remaining={remaining}, "
                f"header={data[pos:pos + 16].hex()}"
            )

        msg = data[pos:pos + n]

        if msg[-4:] != b"7777":

            raise ValueError(
                f"Invalid GRIB trailer at pos={pos}"
            )

        yield msg

        pos += n


def validate_grib(data):
    """
    全メッセージをecCodesで検証する。
    """

    count = 0

    for msg in grib_messages(data):

        gid = eccodes.codes_new_from_message(msg)

        try:
            pass

        finally:
            eccodes.codes_release(gid)

        count += 1

    if count == 0:

        raise ValueError(
            "No GRIB messages found"
        )

    return count


# ============================================================
# GRIBキャッシュ
# ============================================================

def cache_path(key):

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    return os.path.join(
        CACHE_DIR,
        digest + ".grib"
    )


def cached_get(key, producer):
    """
    キャッシュがあれば検証して再利用。

    壊れたキャッシュは削除して再取得する。
    新しいデータも保存前にGRIB検証する。
    """

    path = cache_path(key)

    # --------------------------------------------------------
    # キャッシュ読み込み
    # --------------------------------------------------------

    if (
        os.path.isfile(path)
        and os.path.getsize(path) > 0
    ):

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
                f"{os.path.basename(path)} "
                f"{e!r}"
            )

            with STATS_LOCK:
                STATS["invalid"] += 1

            try:
                os.remove(path)
            except OSError:
                pass

    # --------------------------------------------------------
    # 新規取得
    # --------------------------------------------------------

    data = producer()

    if not data:

        raise RuntimeError(
            f"Empty GRIB: {key}"
        )

    # 保存前に必ず検証
    validate_grib(data)

    fd, tmp = tempfile.mkstemp(
        dir=CACHE_DIR,
        suffix=".tmp"
    )

    try:

        with os.fdopen(fd, "wb") as f:
            f.write(data)

        os.replace(tmp, path)

    finally:

        if os.path.exists(tmp):
            os.remove(tmp)

    with STATS_LOCK:

        STATS["miss"] += 1
        STATS["download_bytes"] += len(data)

    return data


def prune_cache():

    now = time.time()

    limit = CACHE_TTL_HOURS * 3600

    removed = 0

    for name in os.listdir(CACHE_DIR):

        path = os.path.join(
            CACHE_DIR,
            name
        )

        try:

            if (
                now - os.path.getmtime(path)
                > limit
            ):

                os.remove(path)
                removed += 1

        except OSError:
            pass

    log(
        f"Cache cleanup: {removed} old files removed"
    )


# ============================================================
# GRIB読み出し
# ============================================================

_grid = {}


def _weights(gid):

    key = (
        eccodes.codes_get(gid, "Ni"),
        eccodes.codes_get(gid, "Nj")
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

            d = 1 / np.maximum(
                [x.distance for x in nearest],
                1e-3
            )

            ws.append((
                np.array([
                    x.index for x in nearest
                ]),
                d / d.sum()
            ))

        _grid[key] = ws

    return _grid[key]


def decode(data):
    """
    GRIB bytes ->
    [(member, var, start, end, 地点配列)]

    var:
      t  = 2m気温[K]
      p  = 降水量[mm]
      sf = 積雪水量[mm]
    """

    out = []

    for msg in grib_messages(data):

        gid = eccodes.codes_new_from_message(msg)

        try:

            sn = eccodes.codes_get(
                gid, "shortName"
            )

            if sn == "unknown" or sn.isdigit():

                category = eccodes.codes_get(
                    gid, "parameterCategory"
                )

                number = eccodes.codes_get(
                    gid, "parameterNumber"
                )

                sn = {
                    (0, 0): "2t",
                    (1, 8): "tp"
                }.get(
                    (category, number),
                    sn
                )

            var = {
                "2t": "t",
                "tp": "p",
                "sf": "sf"
            }.get(sn)

            if not var:
                continue

            try:

                mem = eccodes.codes_get(
                    gid, "number"
                )

            except Exception:

                mem = 0

            values = eccodes.codes_get_values(gid)

            arr = np.array([
                (
                    values[index] * weights
                ).sum()

                for index, weights in _weights(gid)
            ])

            units = eccodes.codes_get(
                gid, "units"
            )

            if (
                var in ("p", "sf")
                and units == "m"
            ):

                arr *= 1000

            out.append((
                mem,
                var,
                eccodes.codes_get(
                    gid, "startStep"
                ),
                eccodes.codes_get(
                    gid, "endStep"
                ),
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

        date = (
            init + dt.timedelta(hours=e)
        ).astimezone(JST).date()

        d.setdefault(
            date,
            {"s": {}, "t": {}}
        )["s"][e] = s

    for e, t in T.items():

        if e <= 0:
            continue

        date = (
            init + dt.timedelta(hours=e)
        ).astimezone(JST).date()

        d.setdefault(
            date,
            {"s": {}, "t": {}}
        )["t"][e] = t

    return {

        k: (
            sum(v["s"].values()),
            np.min(
                list(v["t"].values()),
                axis=0
            ) - 273.15
        )

        for k, v in sorted(d.items())

        if (
            len(v["s"]) == 4
            and len(v["t"]) == 4
        )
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
            0.5 * (T[a] + T[e]) - 273.15
            <= SNOW_T_C,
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

        e: np.maximum(
            C[e] - C[e - 6],
            0
        )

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
            f"{NOMADS}/aigfs/prod/"
            f"aigfs.{ymd}/{hh}/"
            f"model/atmos/grib2/"
            f"aigfs.t{hh}z.sfc.f{f:03d}.grib2"
        )

    return (
        f"{NOMADS}/aigefs/prod/"
        f"aigefs.{ymd}/{hh}/"
        f"mem{mem:03d}/"
        f"model/atmos/grib2/"
        f"aigefs.t{hh}z.sfc.f{f:03d}.grib2"
    )


def noaa_get(url):
    """
    .idxからTMP/APCPのみRange取得。

    以下の場合はGRIB全体を取得する。

    - Rangeが206以外を返す
    - Content-Rangeが不正
    - 取得サイズが不一致
    - GRIB構造が不正
    - idxから対象データを抽出できない
    """

    def response_info(r):

        history = [
            {
                "status": h.status_code,
                "location": h.headers.get("Location"),
                "url": h.url,
            }
            for h in r.history
        ]

        return (
            f"status={r.status_code}, "
            f"url={r.url}, "
            f"content_type={r.headers.get('Content-Type')}, "
            f"size={len(r.content)}, "
            f"redirects={history}"
        )

    def full_download():

        log(
            f"[NOAA] Full download fallback: "
            f"{url.split('/')[-1]}"
        )

        r = S.get(
            url,
            timeout=(30, 240),
            allow_redirects=True
        )

        log(f"[NOAA] Full response: {response_info(r)}")

        # raise_for_status()は3xxを例外にしないため、200を明示確認
        if r.status_code != 200:

            raise RuntimeError(
                f"Full download HTTP {r.status_code}: "
                f"{response_info(r)}"
            )

        if not r.content.startswith(b"GRIB"):

            raise RuntimeError(
                "Full download is not GRIB: "
                f"{response_info(r)}, "
                f"header={r.content[:120]!r}"
            )

        validate_grib(r.content)

        return r.content

    def download():

        r = S.get(
            url + ".idx",
            timeout=(20, 60),
            allow_redirects=True
        )

        if r.status_code != 200:

            log(
                f"[NOAA] IDX unavailable: "
                f"{response_info(r)}"
            )
            return full_download()

        idx_head = r.content[:256].lstrip().lower()

        if (
            idx_head.startswith(b"<!doctype html")
            or idx_head.startswith(b"<html")
            or b"<html" in idx_head
        ):

            log(
                f"[NOAA] IDX returned HTML: "
                f"{response_info(r)}"
            )
            return full_download()

        lines = [
            line.split(":")
            for line in r.text.splitlines()
            if line.strip()
        ]

        chunks = []

        try:

            for i, line in enumerate(lines):

                if len(line) < 5:
                    continue

                selected = (
                    (
                        line[3] == "TMP"
                        and line[4] == "2 m above ground"
                    )
                    or
                    (
                        line[3] == "APCP"
                        and line[4] == "surface"
                    )
                )

                if not selected:
                    continue

                start = int(line[1])

                # 次のidxレコードの直前まで
                end = (
                    int(lines[i + 1][1]) - 1
                    if i + 1 < len(lines)
                    else None
                )

                range_value = (
                    f"bytes={start}-{end}"
                    if end is not None
                    else f"bytes={start}-"
                )

                g = S.get(
                    url,
                    headers={
                        "Range": range_value,
                        "Accept-Encoding": "identity",
                    },
                    timeout=(30, 180),
                    allow_redirects=True
                )

                # Rangeには206が必須。リダイレクト先情報も残す。
                if g.status_code != 206:

                    raise RuntimeError(
                        f"Range HTTP {g.status_code}: "
                        f"{response_info(g)}"
                    )

                # Content-Rangeを検証
                cr = g.headers.get(
                    "Content-Range",
                    ""
                )

                match = re.match(
                    r"bytes (\d+)-(\d+)/(\d+|\*)",
                    cr
                )

                if not match:

                    raise RuntimeError(
                        f"Invalid Content-Range: {cr}"
                    )

                actual_start = int(match.group(1))
                actual_end = int(match.group(2))

                if actual_start != start:

                    raise RuntimeError(
                        f"Range start mismatch: "
                        f"{actual_start} != {start}"
                    )

                if (
                    end is not None
                    and actual_end != end
                ):

                    raise RuntimeError(
                        f"Range end mismatch: "
                        f"{actual_end} != {end}"
                    )

                expected = (
                    end - start + 1
                    if end is not None
                    else None
                )

                if (
                    expected is not None
                    and len(g.content) != expected
                ):

                    raise RuntimeError(
                        f"Range size mismatch: "
                        f"{len(g.content)} != {expected}"
                    )

                if not g.content.startswith(b"GRIB"):

                    raise RuntimeError(
                        "Range response is not GRIB"
                    )

                # 各チャンクを個別に検証
                validate_grib(g.content)

                chunks.append(g.content)

            if not chunks:

                raise RuntimeError(
                    "No TMP/APCP messages found in idx"
                )

            data = b"".join(chunks)

            # 結合後も検証
            validate_grib(data)

            return data

        except Exception as e:

            log(
                f"[NOAA] Range failed: {e!r}"
            )

            log(
                "[NOAA] Switching to full GRIB download"
            )

            return full_download()

    return cached_get(
        "NOAA:" + url,
        download
    )


def noaa_latest():
    """
    使用する全メンバーのf264が揃っている
    最新サイクルを返す。
    """

    now = dt.datetime.now(UTC).replace(
        minute=0,
        second=0,
        microsecond=0
    )

    base = now.replace(
        hour=now.hour // 6 * 6
    )

    for k in range(8):

        init = base - dt.timedelta(
            hours=6 * k
        )

        urls = [
            noaa_url(
                init,
                MAX_STEP,
                m
            )
            for m in NOAA_MEMBERS
        ]

        codes = []

        for u in urls:

            try:

                codes.append(
                    S.head(
                        u,
                        timeout=(15, 30),
                        allow_redirects=True
                    ).status_code
                )

            except requests.RequestException:

                codes.append(-1)

        log(
            f"[NOAA] check "
            f"{init:%Y-%m-%d %H UTC}: {codes}"
        )

        if all(c == 200 for c in codes):

            return init

    return None


def fetch_noaa_many(urls, label):

    results = [None] * len(urls)

    with ThreadPoolExecutor(
        max_workers=N_WORKERS
    ) as ex:

        futures = {
            ex.submit(
                noaa_get,
                url
            ): i

            for i, url in enumerate(urls)
        }

        done = 0
        total_bytes = 0

        for future in as_completed(futures):

            i = futures[future]

            data = future.result()

            results[i] = data

            done += 1

            total_bytes += len(data)

            if (
                done % 5 == 0
                or done == len(urls)
            ):

                log(
                    f"[{label}] "
                    f"{done}/{len(urls)} "
                    f"({done / len(urls) * 100:.1f}%) "
                    f"{total_bytes / 1024**2:.1f} MB"
                )

    return results


def run_noaa(init):

    log(
        f"[NOAA] Start: "
        f"{init:%Y-%m-%d %H UTC}"
    )

    ens = []

    # --------------------------------------------------------
    # AIGEFS
    # --------------------------------------------------------

    for j, m in enumerate(
        NOAA_MEMBERS,
        1
    ):

        t0 = time.monotonic()

        log(
            f"[NOAA] Member "
            f"{j}/{len(NOAA_MEMBERS)} "
            f"mem{m:03d}"
        )

        urls = [
            noaa_url(init, f, m)
            for f in STEPS
        ]

        bufs = fetch_noaa_many(
            urls,
            f"NOAA mem{m:03d}"
        )

        daily = noaa_daily(
            init,
            bufs
        )

        ens.append(daily)

        log(
            f"[NOAA] mem{m:03d} completed "
            f"in {time.monotonic() - t0:.1f}s"
        )

    if len(ens) != N_NOAA_MEMBERS:

        raise RuntimeError(
            f"AIGEFS member count mismatch: "
            f"{len(ens)} != {N_NOAA_MEMBERS}"
        )

    # --------------------------------------------------------
    # AIGFS deterministic
    # --------------------------------------------------------

    master = None

    try:

        log("[NOAA] AIGFS master start")

        urls = [
            noaa_url(init, f)
            for f in STEPS
        ]

        bufs = fetch_noaa_many(
            urls,
            "NOAA master"
        )

        master = noaa_daily(
            init,
            bufs
        )

    except Exception as e:

        log(
            f"[NOAA] AIGFS master skipped: {e!r}"
        )

    log(
        f"[NOAA] Completed: "
        f"{len(ens)} members"
    )

    return ens, master


# ============================================================
# ECMWF
# ============================================================

def ecmwf_client():

    from ecmwf.opendata import Client

    return Client(
        source=os.getenv(
            "ECMWF_SOURCE",
            "ecmwf"
        )
    )


def ecmwf_latest():

    t = ecmwf_client().latest(
        model="aifs-ens",
        stream="enfo",
        type="pf",
        step=MAX_STEP,
        param="2t"
    )

    return t.replace(
        tzinfo=UTC
    )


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

                p = os.path.join(
                    d,
                    "x.grib2"
                )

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

        data = cached_get(
            "ECMWF:" + key,
            download
        )

        log(
            f"[ECMWF] {label}: "
            f"{len(data) / 1024**2:.1f} MB "
            f"({time.monotonic() - t0:.1f}s)"
        )

        return decode(data)

    def group(msgs):

        g = {}

        for m in msgs:

            g.setdefault(
                m[0],
                []
            ).append(m)

        return [
            ecmwf_daily(init, v)

            for _, v in sorted(g.items())
        ]

    log(
        f"[ECMWF] Start: "
        f"{init:%Y-%m-%d %H UTC}"
    )

    ens = []

    # --------------------------------------------------------
    # Control
    # --------------------------------------------------------

    log("[ECMWF] Control forecast")

    control_msgs = fetch(
        "control",
        model="aifs-ens",
        stream="enfo",
        type="cf"
    )

    control = group(control_msgs)

    if len(control) != 1:

        raise RuntimeError(
            f"Expected 1 control member, got {len(control)}"
        )

    ens.extend(control)

    # --------------------------------------------------------
    # Perturbed
    # --------------------------------------------------------

    for i in range(
        0,
        len(ECMWF_MEMBERS),
        5
    ):

        nums = ECMWF_MEMBERS[
            i:i + 5
        ]

        log(
            f"[ECMWF] Perturbed "
            f"{i + 1}-{i + len(nums)}"
            f"/{len(ECMWF_MEMBERS)} "
            f"{nums}"
        )

        msgs = fetch(
            f"perturbed {nums}",
            model="aifs-ens",
            stream="enfo",
            type="pf",
            number=nums
        )

        members = group(msgs)

        ens.extend(members)

        log(
            f"[ECMWF] Perturbed batch "
            f"completed: {len(members)} members"
        )

    log(
        f"[ECMWF] AIFS-ENS: "
        f"{len(ens)} members"
    )

    if len(ens) != N_ECMWF_MEMBERS:

        raise RuntimeError(
            f"AIFS-ENS member count mismatch: "
            f"{len(ens)} != {N_ECMWF_MEMBERS}"
        )

    # --------------------------------------------------------
    # AIFS-single
    # --------------------------------------------------------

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

            raise RuntimeError(
                "AIFS-single returned no members"
            )

        master = single[0]

    except Exception as e:

        log(
            f"[ECMWF] AIFS-single skipped: {e!r}"
        )

    log("[ECMWF] Completed")

    return ens, master


# ============================================================
# JSON
# ============================================================

def pack(model_id, label, init, ens, master):

    if not ens:

        raise ValueError(
            "No ensemble members"
        )

    dates = sorted(
        set.intersection(
            *[
                set(m)
                for m in ens
            ]
        )
    )[::DAY_STEP][:NDAYS]

    if not dates:

        raise ValueError(
            "No common forecast dates among ensemble members"
        )

    def r(a, n):

        return [
            None if not np.isfinite(x)
            else round(float(x), n)

            for x in a
        ]

    ensd = {

        c: {

            "tmin": [

                r(
                    [
                        m[d][1][i]
                        for m in ens
                    ],
                    1
                )

                for d in dates
            ],

            "swe": [

                r(
                    [
                        m[d][0][i]
                        for m in ens
                    ],
                    2
                )

                for d in dates
            ]

        }

        for i, c in enumerate(NAMES)
    }

    ms = None

    if master:

        def g(d, k, i):

            return (
                master[d][k][i]
                if d in master
                else np.nan
            )

        ms = {

            c: {

                "tmin": [

                    r(
                        [
                            g(d, 1, i)
                            for d in dates
                        ],
                        1
                    )

                    for d in dates
                ],

                "swe": [

                    r(
                        [
                            g(d, 0, i)
                            for d in dates
                        ],
                        2
                    )

                    for d in dates
                ]

            }

            for i, c in enumerate(NAMES)
        }

    dates_json = [
        d.isoformat()
        for d in dates
    ]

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

    ens_hash = fingerprint({
        "dates": dates_json,
        "ens": ensd,
    })

    master_hash = (
        fingerprint({
            "dates": dates_json,
            "master": ms,
        })
        if ms is not None
        else None
    )

    data_hash = fingerprint({
        "dates": dates_json,
        "ens_hash": ens_hash,
        "master_hash": master_hash,
    })

    model_names = {
        "aigefs": {
            "ensemble": "AIGEFS",
            "deterministic": "AIGFS",
        },
        "aifs": {
            "ensemble": "AIFS-ENS",
            "deterministic": "AIFS-single",
        },
    }

    names = model_names.get(model_id, {})

    return {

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

    log(
        f"NOAA members: "
        f"{NOAA_MEMBERS} "
        f"(total={N_NOAA_MEMBERS})"
    )

    log(
        f"ECMWF total members: "
        f"{N_ECMWF_MEMBERS}"
    )

    log(
        f"ECMWF Control: 1"
    )

    log(
        f"ECMWF Perturbed: "
        f"{ECMWF_MEMBERS}"
    )

    log(
        f"Forecast: 0-{MAX_STEP}h / 6h"
    )

    log(
        f"NOAA download workers: {N_WORKERS}"
    )

    log(
        f"Cities: {len(CITIES)}"
    )

    prune_cache()

    # --------------------------------------------------------
    # JSON読み込み
    # --------------------------------------------------------

    if os.path.exists(OUT):

        with open(
            OUT,
            encoding="utf-8"
        ) as f:

            state = json.load(f)

    else:

        state = {
            "models": {}
        }

    state.setdefault(
        "models",
        {}
    )

    changed = False

    # --------------------------------------------------------
    # 更新対象
    # --------------------------------------------------------

    jobs = [

        (
            "aigefs",
            "AIGEFS (ENS)",
            noaa_latest,
            run_noaa,
            N_NOAA_MEMBERS
        ),

        (
            "aifs",
            "AIFS-ENS",
            ecmwf_latest,
            run_ecmwf,
            N_ECMWF_MEMBERS
        )

    ]

    # --------------------------------------------------------
    # 各モデル処理
    # --------------------------------------------------------

    for key, label, latest, run, expected_members in jobs:

        t0 = time.monotonic()

        try:

            log(
                f"========== {label} =========="
            )

            init = latest()

            if not init:

                log(
                    f"[{key}] No available forecast"
                )

                continue

            old_model = (
                state["models"].get(key, {})
            )

            old_init = old_model.get("init")

            old_members = old_model.get("members")

            init_str = init.strftime(FMT)

            log(
                f"[{key}] Latest init: "
                f"{init:%Y-%m-%d %H UTC}"
            )

            log(
                f"[{key}] Existing members: "
                f"{old_members}"
            )

            log(
                f"[{key}] Expected members: "
                f"{expected_members}"
            )

            # ------------------------------------------------
            # 更新判定
            # ------------------------------------------------

            if (
                init_str == old_init
                and old_members == expected_members
                and old_model.get("model_id") == key
                and bool(old_model.get("data_hash"))
            ):

                log(
                    f"[{key}] Already up to date. Skip."
                )

                continue

            log(
                f"[{key}] Update required. Downloading..."
            )

            # ------------------------------------------------
            # 取得
            # ------------------------------------------------

            ens, master = run(init)

            if len(ens) != expected_members:

                raise RuntimeError(
                    f"Unexpected member count: "
                    f"{len(ens)} != {expected_members}"
                )

            # ------------------------------------------------
            # JSON生成
            # ------------------------------------------------

            new_model = pack(
                key,
                label,
                init,
                ens,
                master
            )

            # モデル間のデータ取り違えを検出するための診断
            for other_key, other_model in state["models"].items():

                if other_key == key:
                    continue

                if (
                    new_model.get("ens_hash")
                    and other_model.get("ens_hash")
                    == new_model.get("ens_hash")
                ):

                    log(
                        f"[WARNING] {key} and {other_key} "
                        "have identical ensemble payloads "
                        f"(ens_hash={new_model['ens_hash']}). "
                        "Check data source and frontend model selection."
                    )

                if (
                    new_model.get("master_hash")
                    and other_model.get("master_hash")
                    == new_model.get("master_hash")
                ):

                    log(
                        f"[WARNING] {key} and {other_key} "
                        "have identical deterministic payloads "
                        f"(master_hash={new_model['master_hash']}). "
                        "Check data source and frontend model selection."
                    )

            log(
                f"[{key}] data_hash={new_model['data_hash']}"
            )

            state["models"][key] = new_model

            changed = True

            log(
                f"[{key}] SUCCESS "
                f"({time.monotonic() - t0:.1f}s)"
            )

        except Exception as e:

            log(
                f"[{key}] FAILED: {e!r}"
            )

    # --------------------------------------------------------
    # JSON保存
    # --------------------------------------------------------

    if changed:

        state["generated"] = (
            dt.datetime.now(UTC).strftime(FMT)
        )

        state["cities"] = NAMES

        os.makedirs(
            os.path.dirname(OUT),
            exist_ok=True
        )

        fd, tmp = tempfile.mkstemp(
            dir=os.path.dirname(OUT),
            suffix=".tmp"
        )

        try:

            with os.fdopen(
                fd,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    state,
                    f,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False
                )

            os.replace(
                tmp,
                OUT
            )

        finally:

            if os.path.exists(tmp):
                os.remove(tmp)

        log(
            f"JSON updated: {OUT}"
        )

    else:

        log(
            "No model updated. JSON unchanged."
        )

    # --------------------------------------------------------
    # 統計
    # --------------------------------------------------------

    show_stats()

    log(
        f"TOTAL TIME: "
        f"{time.monotonic() - START_TIME:.1f}s"
    )

    log(
        "========== UPDATE END =========="
    )


if __name__ == "__main__":

    main()
