"""temp_remote B3: frozen Prithvi-EO-1.0-100M encoding of staged patches (GPU job).

Input processing (recorded for provenance):
  * input units: surface reflectance x 10000 (int16), band order BLUE, GREEN, RED,
    NIR, SWIR1, SWIR2 = HLS B02-B07 order used in Prithvi pre-training;
  * normalisation: (x - mean) / std with the config.json mean/std of the pinned revision;
  * missing pixels (-32768, no valid observation) -> 0.0001 after normalisation,
    the official Prithvi inference no-data convention (approximately the band mean);
  * temporal configuration: T=1 (single composite); pilot also runs T=3 with the
    same composite repeated, because the model was pre-trained on 3 time steps;
  * no masking (forward_features), output = final normed tokens (B, 1+196, 768);
    pooling = mean over the 196 patch tokens (CLS excluded) -> 768-d float32.
Pilot also encodes a subset in float32 to check float16-autocast equivalence.

Output: $SCRATCH/temp_remote/work/emb_<run>/{emb_<variant>.npy, index.parquet, bench.json}
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
W = os.path.join(ROOT, "weights")
MISSING = -32768
NO_DATA_FLOAT = 0.0001


def load_encoder(T, device):
    import sys
    sys.path.insert(0, W)
    from prithvi_mae import PrithviMAE
    cfg = json.load(open(os.path.join(W, "config.json")))["pretrained_cfg"]
    keys = ["img_size", "patch_size", "in_chans", "embed_dim", "depth", "num_heads",
            "decoder_embed_dim", "decoder_depth", "decoder_num_heads", "mlp_ratio"]
    m = PrithviMAE(num_frames=T, **{k: cfg[k] for k in keys})
    sd = torch.load(os.path.join(W, "Prithvi_EO_V1_100M.pt"), map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if "pos_embed" not in k}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    bad = [k for k in missing if "pos_embed" not in k]
    assert not bad and not unexpected, (bad, unexpected)
    return m.encoder.to(device).eval(), np.array(cfg["mean"], "float32"), np.array(cfg["std"], "float32")


def normalise(refl, mean, std):
    x = refl.astype("float32")
    miss = refl == MISSING
    x = (x - mean[:, None, None]) / std[:, None, None]
    x[miss] = NO_DATA_FLOAT
    return x


@torch.no_grad()
def encode(enc, x, T, fp16):
    t = torch.from_numpy(x).cuda(non_blocking=True)            # B, C, H, W
    t = t.unsqueeze(2).repeat(1, 1, T, 1, 1)                     # B, C, T, H, W
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        tok = enc.forward_features(t)[-1]
    return tok[:, 1:, :].float().mean(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--variants", default="T1_fp16", help="comma list of T{1,3}_{fp16,fp32}")
    ap.add_argument("--fp32-subset", type=int, default=0, help="also encode first N patches in fp32")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out-tag", default="", help="output to work/emb_<run><tag> (e.g. _gpubench)")
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--extra-stage", default="", help="also read summer/winter arrays from staging/<this> (pilot reuse)")
    a = ap.parse_args()

    stage = os.path.join(ROOT, "staging", a.run)
    out = os.path.join(ROOT, "work", f"emb_{a.run}{a.out_tag}")
    os.makedirs(out, exist_ok=True)
    print("device:", torch.cuda.get_device_name(0), flush=True)

    variants = a.variants.split(",")
    if a.fp32_subset:
        variants += [v.replace("fp16", "fp32") + "_subset" for v in variants if "fp16" in v]
    encs = {}
    for v in variants:
        encs[v], mean, std = load_encoder(int(v[1]), "cuda")
    embs = {v: [] for v in variants}
    gpu_s = {v: 0.0 for v in variants}
    idx_rows, t_io, n_seen = [], 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    t_all = time.time()
    shards = sorted(glob.glob(os.path.join(stage, "**", "shard_*.npz"), recursive=True))
    if a.max_shards:
        shards = shards[: a.max_shards]
    extra = []
    if a.extra_stage:   # identical patch/product definitions fetched in the pilot (same code, same manifest)
        extra = sorted(glob.glob(os.path.join(ROOT, "staging", a.extra_stage, "shard_*.npz")))
    shards = [(f, False) for f in shards] + [(f, True) for f in extra]
    seen = set()
    for f, is_extra in shards:   # stream shard by shard
        t0 = time.time()
        z = np.load(f)
        keys = [k for k in z.files if k.endswith("|refl")]
        if is_extra:   # pilot reuse: main seasonal composites only, never duplicates
            keys = [k for k in keys if k.split("|")[1] in ("summer", "winter")]
        keys = [k for k in keys if tuple(k.split("|")[:2]) not in seen]
        seen.update(tuple(k.split("|")[:2]) for k in keys)
        refl = [z[k] for k in keys]
        for k in keys:
            pid, prod, _ = k.split("|")
            nobs, snow = z[f"{pid}|{prod}|nobs"], z[f"{pid}|{prod}|snowpct"]
            idx_rows.append(dict(patch_id=pid, product=prod,
                                 shard=("pilot/" if is_extra else "") + os.path.relpath(f, os.path.dirname(f) if is_extra else stage),
                                 missing_frac=float((nobs == 0).mean()),
                                 median_nobs=float(np.median(nobs)),
                                 mean_snowpct=float(snow[nobs > 0].mean()) if (nobs > 0).any() else np.nan))
        x_all = np.stack([normalise(r, mean, std) for r in refl]) if refl else None
        t_io += time.time() - t0
        if x_all is None:
            continue
        for v in variants:
            n_take = len(x_all)
            if v.endswith("_subset"):
                n_take = max(0, min(len(x_all), a.fp32_subset - n_seen))
            if n_take == 0:
                continue
            torch.cuda.synchronize(); t0 = time.time()
            for s in range(0, n_take, a.batch):
                embs[v].append(encode(encs[v], x_all[s:min(s + a.batch, n_take)], int(v[1]), "fp16" in v))
            torch.cuda.synchronize(); gpu_s[v] += time.time() - t0
        n_seen += len(x_all)
    idx = pd.DataFrame(idx_rows)
    bench = {"n_patches": len(idx), "io_and_normalise_seconds": t_io, "wall_seconds": time.time() - t_all,
             "device": torch.cuda.get_device_name(0), "batch": a.batch,
             "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "variants": {}}
    for v in variants:
        E = np.concatenate(embs[v]).astype("float32")
        np.save(os.path.join(out, f"emb_{v}.npy"), E)
        bench["variants"][v] = {"n": len(E), "gpu_seconds": gpu_s[v], "patches_per_s": len(E) / max(gpu_s[v], 1e-9)}
        print(f"{v}: {len(E)} patches, {gpu_s[v]:.1f} GPU-s = {len(E)/max(gpu_s[v],1e-9):.1f}/s", flush=True)
    print(f"io+normalise {t_io:.1f}s; peak GPU mem {bench['peak_mem_gb']:.2f} GB", flush=True)
    idx.to_parquet(os.path.join(out, "index.parquet"), index=False)
    json.dump(bench, open(os.path.join(out, "bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
