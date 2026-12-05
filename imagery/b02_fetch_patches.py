"""temp_remote B2: fetch Landsat seasonal-composite patches from Earth Engine into
temporary staging shards (CPU job; no GPU held while waiting on the network).

Composite definition (recorded in the provenance file by b05):
  * Collection 2 Level-2 Tier 1 surface reflectance:
      1990s, 2000s: LANDSAT/LT05/C02/T1_L2  SR_B1,B2,B3,B4,B5,B7
      2010s       : LANDSAT/LC08/C02/T1_L2  SR_B2,B3,B4,B5,B6,B7
    renamed to Prithvi order BLUE, GREEN, RED, NIR, SWIR1, SWIR2.
  * windows: 1994-96 / 2004-06 / 2014-16; summer = Jun-Aug of each year,
    winter = Dec(y-1)-Feb(y) for each year y of the window.
  * masks: QA_PIXEL fill(0), dilated cloud(1), cirrus(2, L8 only), cloud(3),
    cloud shadow(4); QA_RADSAT != 0 (any saturation). Snow (bit 5) is KEPT and
    its frequency recorded.
  * reflectance = DN * 2.75e-5 - 0.2, then x10000 (HLS-like units), per-pixel median
    over valid observations, rounded to int16; missing pixel = -32768.
  * extra bands: nobs (valid observations, uint8) and snowpct (share of valid
    observations flagged snow, 0-100).
  * grid: EPSG:5070, 30 m, 224 x 224, upper-left from the manifest; EE default
    (nearest-neighbour) resampling.
Optional extra products for the pilot: single-year summer composites (stability
check) and NLCD 2006 / 2016 impervious + land cover (linear-probe check).

Output: $SCRATCH/temp_remote/staging/<run>/shard_#####.npz + requests_log.csv
Resumable: (patch_id, product) pairs already logged as ok are skipped.
"""
import argparse
import concurrent.futures as cf
import csv
import os
import random
import time

import ee
import numpy as np
import pandas as pd

PROJECT = "YOUR-GEE-PROJECT-ID"
URLS = {"standard": "https://earthengine.googleapis.com",
        "highvolume": "https://earthengine-highvolume.googleapis.com"}
ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
STD = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
SENSORS = {"L5": ("LANDSAT/LT05/C02/T1_L2", ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]),
           "L8": ("LANDSAT/LC08/C02/T1_L2", ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])}
WINDOWS = {"1990s": ("L5", [1994, 1995, 1996]),
           "2000s": ("L5", [2004, 2005, 2006]),
           "2010s": ("L8", [2014, 2015, 2016])}
STAB = {"1990s": ("L5", [1995, 1996]), "2010s": ("L8", [2015, 2016])}   # single-year pairs
NLCD = {"2000s": "2006", "2010s": "2016"}
MISSING = -32768
REDUCER = "separate"     # set by --reducer


def season_filter(years, season):
    if season == "summer":
        rngs = [ee.Filter.date(f"{y}-06-01", f"{y}-09-01") for y in years]
    else:
        rngs = [ee.Filter.date(f"{y-1}-12-01", f"{y}-03-01") for y in years]
    return rngs[0] if len(rngs) == 1 else ee.Filter.Or(*rngs)


def prep(sensor):
    _, bands = SENSORS[sensor]
    bad_bits = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | ((1 << 2) if sensor == "L8" else 0)

    def f(img):
        qa = img.select("QA_PIXEL")
        valid = qa.bitwiseAnd(bad_bits).eq(0).And(img.select("QA_RADSAT").eq(0))
        snow = qa.bitwiseAnd(1 << 5).neq(0).rename("snow")
        sr = img.select(bands).multiply(2.75e-5).add(-0.2).multiply(10000).rename(STD)
        return sr.addBands(snow).updateMask(valid)
    return f


def landsat_expr(sensor, years, season, region):
    cid, _ = SENSORS[sensor]
    col = (ee.ImageCollection(cid).filterBounds(region).filter(season_filter(years, season))
           .map(prep(sensor)))
    if REDUCER == "combined":   # one pass over the masked collection; same outputs by construction
        red = ee.Reducer.median().combine(ee.Reducer.count(), sharedInputs=True) \
                                 .combine(ee.Reducer.mean(), sharedInputs=True)
        r = col.select(STD + ["snow"]).reduce(red)
        refl = r.select([f"{b}_median" for b in STD], STD).round().toInt16().unmask(MISSING)
        nobs = r.select(["BLUE_count"], ["nobs"]).unmask(0).toUint8()
        snow = r.select(["snow_mean"], ["snowpct"]).multiply(100).round().unmask(0).toUint8()
        return refl.addBands(nobs).addBands(snow)
    refl = col.select(STD).median().round().toInt16().unmask(MISSING)
    nobs = col.select("BLUE").count().unmask(0).toUint8().rename("nobs")
    snow = col.select("snow").mean().multiply(100).round().unmask(0).toUint8().rename("snowpct")
    return refl.addBands(nobs).addBands(snow)


def nlcd_expr(year):
    img = ee.Image(f"USGS/NLCD_RELEASES/2019_REL/NLCD/{year}")
    return img.select(["impervious", "landcover"]).toUint8().unmask(0)


def grid(ulx, uly):
    return {"dimensions": {"width": 224, "height": 224},
            "affineTransform": {"scaleX": 30, "shearX": 0, "translateX": float(ulx),
                                "shearY": 0, "scaleY": -30, "translateY": float(uly)},
            "crsCode": "EPSG:5070"}


def build(product, row):
    """product: 'summer' | 'winter' | 'stab_<year>' | 'nlcd'."""
    ulx, uly = row.ulx_5070, row.uly_5070
    region = ee.Geometry.Rectangle([ulx, uly - 224 * 30, ulx + 224 * 30, uly],
                                   proj="EPSG:5070", geodesic=False)
    if product in ("summer", "winter"):
        sensor, years = WINDOWS[row.decade]
        return landsat_expr(sensor, years, product, region)
    if product.startswith("stab_"):
        y = int(product.split("_")[1])
        sensor = "L5" if y < 2013 else "L8"
        return landsat_expr(sensor, [y], "summer", region)
    if product == "nlcd":
        return nlcd_expr(NLCD[row.decade])
    raise ValueError(product)


def fetch_one(product, row, max_tries=6):
    t0, tries = time.time(), 0
    while True:
        tries += 1
        try:
            arr = ee.data.computePixels({"expression": build(product, row),
                                         "fileFormat": "NUMPY_NDARRAY",
                                         "grid": grid(row.ulx_5070, row.uly_5070)})
            return arr, tries, time.time() - t0, "ok", ""
        except Exception as e:  # noqa: BLE001  - logged, bounded retries
            msg = str(e)[:200].replace("\n", " ")
            retriable = any(s in msg for s in ("429", "Too Many", "503", "500", "timed out", "Deadline", "Connection"))
            if not retriable or tries >= max_tries:
                return None, tries, time.time() - t0, "fail", msg
            time.sleep(min(60, 2 ** tries) + random.random())


def to_arrays(product, arr):
    if product == "nlcd":
        return {"imperv": arr["impervious"], "landcover": arr["landcover"]}
    refl = np.stack([arr[b] for b in STD], 0).astype(np.int16)
    return {"refl": refl, "nobs": arr["nobs"].astype(np.uint8), "snowpct": arr["snowpct"].astype(np.uint8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="CSV with columns patch_id, product")
    ap.add_argument("--run", required=True)
    ap.add_argument("--endpoint", choices=list(URLS), default="highvolume")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reducer", choices=["separate", "combined"], default="separate")
    a = ap.parse_args()
    global REDUCER
    REDUCER = a.reducer

    ee.Initialize(project=PROJECT, opt_url=URLS[a.endpoint])
    man = pd.read_parquet(os.path.join(ROOT, "work", "patch_manifest_v1.parquet")).set_index("patch_id")
    tasks = pd.read_csv(a.tasks)
    out = os.path.join(ROOT, "staging", a.run)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "requests_log.csv")
    done = set()
    if os.path.exists(log_path):
        lg = pd.read_csv(log_path)
        done = set(zip(lg.loc[lg.status == "ok", "patch_id"], lg.loc[lg.status == "ok", "product"]))
    tasks = tasks[[(p, q) not in done for p, q in zip(tasks.patch_id, tasks["product"])]]
    if a.limit:
        tasks = tasks.head(a.limit)
    n_shard0 = len([f for f in os.listdir(out) if f.startswith("shard_")])
    print(f"{len(tasks)} requests to do ({len(done)} already ok); endpoint={a.endpoint} workers={a.workers}", flush=True)

    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as fh, cf.ThreadPoolExecutor(a.workers) as pool:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["patch_id", "product", "endpoint", "workers", "t_end", "seconds", "tries",
                        "status", "missing_frac", "median_nobs", "shard", "error"])
        run_tasks(tasks, man, pool, w, fh, out, n_shard0, a)


def run_tasks(tasks, man, pool, w, fh, out, n_shard0, a, fetch=None):
    """Sliding window: keep `workers` requests in flight at all times (no per-shard barrier);
    completed results are buffered and flushed as a shard every `shard` completions.
    A shard is written atomically BEFORE its rows are logged, so a killed job never logs unsaved data."""
    fetch = fetch or fetch_one
    it = iter(zip(tasks.patch_id, tasks["product"]))
    inflight = {}

    def submit_next():
        nxt = next(it, None)
        if nxt is None:
            return False
        p, q = nxt
        inflight[pool.submit(fetch, q, man.loc[p])] = (p, q)
        return True

    for _ in range(a.workers):
        if not submit_next():
            break
    t_run, n_done, s_i = time.time(), 0, 0
    keep, rows = {}, []

    def flush():
        nonlocal keep, rows, s_i
        shard_name = f"shard_{n_shard0 + s_i:05d}.npz"
        if keep:
            tmp_path = os.path.join(out, "tmp_" + shard_name)   # not matched by shard_*.npz
            np.savez(tmp_path, **keep)
            os.replace(tmp_path, os.path.join(out, shard_name))
        w.writerows([r[:10] + [shard_name if r[7] == "ok" else ""] + r[11:] for r in rows])
        fh.flush()
        print(f"  shard {shard_name}: {len(keep)} arrays; {n_done}/{len(tasks)} requests, "
              f"{n_done / (time.time() - t_run):.2f} req/s", flush=True)
        keep, rows, s_i = {}, [], s_i + 1

    while inflight:
        done, _ = cf.wait(list(inflight), return_when=cf.FIRST_COMPLETED)
        for fut in done:
            p, q = inflight.pop(fut)
            submit_next()
            arr, tries, sec, status, err = fut.result()
            miss = med = np.nan
            if status == "ok":
                d = to_arrays(q, arr)
                if "refl" in d:
                    miss = float((d["nobs"] == 0).mean())
                    med = float(np.median(d["nobs"]))
                for k, v in d.items():
                    keep[f"{p}|{q}|{k}"] = v
            rows.append([p, q, a.endpoint, a.workers, f"{time.time():.1f}", f"{sec:.2f}", tries, status,
                         miss, med, "", err])
            n_done += 1
            if len(rows) >= a.shard:
                flush()
    if rows:
        flush()


if __name__ == "__main__":
    main()
