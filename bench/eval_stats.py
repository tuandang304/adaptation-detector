"""Stage 5b: image-level uncertainty and split composition for the held-out benchmark.

Stage 5 deleted its detections at the end of the run, so its held-out gains carry no
interval over test images, and the weather splits were never checked for time-of-day
composition. This node re-evaluates the three methods that carry the paper's claim
(stock, divdet control, DH-PSC), all three seeds, on the identical frozen splits, keeps
every detection, and reports:

  1. timeofday x weather composition of each held-out split, from BDD attributes;
  2. a paired image-level bootstrap (100 resamples) of DH-PSC minus stock and minus
     divdet on pooled unseen, foggy and Cityscapes val;
  3. the per-split metrics again, as a reproduction check against Stage 5.

No new model, no tuning. Headline output: outputs/stage5b_stats.json.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import data as D, evaluate, predict
from .eval_heldout import prep_bdd_unseen, prep_cityscapes_val

BDD = D.BDD
SPLITS = ["snowy", "foggy", "overcast", "duskclear"]
METHODS = ["stock", "ctrl", "dhpsc"]
TAGS = [f"{m}_s{s}" for m in METHODS for s in range(3)]
CKPT_REF = "cietlak/adaptdet-100ep-ckpts"
BOOT_REPS = int(os.environ.get("STAGE5B_REPS", "100"))
BOOT_MIN_SCORE = 0.01   # AP is unchanged above this; keeps the bootstrap cheap
BOOT_BUDGET_S = int(os.environ.get("STAGE5B_BUDGET_S", "3600"))
CATS = [{"id": i, "name": n, "supercategory": "bdd"} for i, n in enumerate(BDD)]
KEYS = ("image_id", "category_id", "bbox", "score")
EMPTY = (np.empty(0, dtype=np.int16), np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32))


# ---------------------------------------------------------------- data views


def load_views(bdd_root: Path, cs_root: Path) -> dict[str, dict]:
    views = {}
    for s in SPLITS:
        views[s] = {
            "gt": json.loads((bdd_root / f"coco_{s}.json").read_text()),
            "ignore": json.loads((bdd_root / f"ignore_{s}.json").read_text()),
        }
    views["cityscapes"] = {"gt": json.loads((cs_root / "coco_val.json").read_text()), "ignore": {}}
    return views


def fast_map(gt: dict, dets: list[dict], max_dets: int = 100) -> dict:
    """mAP@[.5:.95] and AP50 at maxDets=100, without the md500 pass (about 6x faster).

    Stage 5 stored mAP50_95_md100 for every split, so these numbers stay comparable
    with the parent run instead of introducing a new metric.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = copy.deepcopy(gt)
        cg.createIndex()
        cd = cg.loadRes(dets) if dets else COCO()
        e = COCOeval(cg, cd, "bbox")
        e.params.maxDets = [1, 10, max_dets]
        e.evaluate()
        e.accumulate()
    p = e.eval["precision"]  # [T, R, K, A, M]
    keep = p[:, :, :, 0, -1]
    keep50 = p[0, :, :, 0, -1]
    return {
        "mAP50_95": round(float(keep[keep > -1].mean()) * 100, 3),
        "mAP50": round(float(keep50[keep50 > -1].mean()) * 100, 3),
        "max_dets": max_dets,
    }


def pooled_view(views: dict[str, dict]) -> dict:
    """Concatenate the four BDD splits with offset image ids, like main._pool_eval."""
    gt = {"images": [], "annotations": [], "categories": CATS}
    for k, s in enumerate(SPLITS):
        off = (k + 1) * 1_000_000
        g = views[s]["gt"]
        gt["images"] += [{**im, "id": int(im["id"]) + off} for im in g["images"]]
        gt["annotations"] += [{**a, "image_id": int(a["image_id"]) + off} for a in g["annotations"]]
    return gt


def composition(data_dir: Path, bdd_root: Path) -> dict:
    raw = D.fetch_kaggle(D.BDD_REF, data_dir / "raw")
    attrs = {}
    for f in ("train", "val"):
        path = next(raw.rglob(f"bdd100k_labels_images_{f}.json"))
        for r in json.loads(path.read_text()):
            attrs[r["name"]] = r.get("attributes") or {}
    out = {}
    for s in SPLITS:
        names = [p.name for p in (bdd_root / s / "images").iterdir()]
        cnt = Counter(
            (attrs.get(n, {}).get("timeofday", "?"), attrs.get(n, {}).get("weather", "?"))
            for n in names
        )
        night = sum(c for (t, _w), c in cnt.items() if t == "night")
        dusk = sum(c for (t, _w), c in cnt.items() if t == "dawn/dusk")
        out[s] = {
            "images": len(names),
            "night": night,
            "dusk": dusk,
            "daytime": sum(c for (t, _w), c in cnt.items() if t == "daytime"),
            "timeofday_x_weather": {f"{t}|{w}": c for (t, w), c in sorted(cnt.items())},
        }
        print(f"[composition] {s}: {out[s]['images']} imgs, night={night} dusk={dusk} "
              f"({100.0 * night / max(1, len(names)):.0f}% night)", flush=True)
    return out


# ---------------------------------------------------------------- inference


def dets_to_arrays(dets: list[dict], max_dets: int = 100) -> dict[str, np.ndarray]:
    """Top-`max_dets` detections per image, sorted by score; AP at maxDets=100 ignores the rest."""
    dets = [d for d in dets if d["score"] >= BOOT_MIN_SCORE]
    iid = np.asarray([d["image_id"] for d in dets], dtype=np.int64)
    cat = np.asarray([d["category_id"] for d in dets], dtype=np.int16)
    box = np.asarray([d["bbox"] for d in dets], dtype=np.float32).reshape(-1, 4)
    score = np.asarray([d["score"] for d in dets], dtype=np.float32)
    order = np.lexsort((-score, iid))
    iid, cat, box, score = iid[order], cat[order], box[order], score[order]
    uniq, first = np.unique(iid, return_index=True)
    rank = np.arange(len(iid)) - first[np.searchsorted(uniq, iid)]
    keep = rank < max_dets
    return {"image_id": iid[keep], "category_id": cat[keep], "bbox": box[keep], "score": score[keep]}


def eval_worker(gpu: int, tags: list[str], ckpt_dir: str, bdd_root: str, cs_root: str, out: str) -> None:
    device = f"cuda:{gpu}"
    views = load_views(Path(bdd_root), Path(cs_root))
    pg = pooled_view(views)
    for tag in tags:
        t0 = time.time()
        pred = predict.load_predictor(str(Path(ckpt_dir) / f"{tag}.pt"), BDD, device=device)
        res = {"tag": tag, "bdd_unseen": {}, "cityscapes_val": {}}
        arrs, dets_by_view = {}, {}
        for v in [*SPLITS, "cityscapes"]:
            gt = views[v]["gt"]
            root = Path(cs_root) if v == "cityscapes" else Path(bdd_root)
            dets = predict.predict_split(pred, root, "val" if v == "cityscapes" else v, 640, gt)
            (res["cityscapes_val"] if v == "cityscapes" else res["bdd_unseen"]).update(
                evaluate.coco_eval(gt, dets) if v == "cityscapes" else {v: evaluate.coco_eval(gt, dets)})
            arrs[v] = dets_to_arrays(dets)
            dets_by_view[v] = dets

        pooled_dets = []
        for k, s in enumerate(SPLITS):
            off = (k + 1) * 1_000_000
            pooled_dets += [{**d, "image_id": int(d["image_id"]) + off} for d in dets_by_view[s]]
            arrs["pooled"] = arrs.get("pooled", {kk: [] for kk in KEYS})
            for kk in KEYS:
                arrs["pooled"][kk].append(arrs[s][kk] + off if kk == "image_id" else arrs[s][kk])
        arrs["pooled"] = {kk: np.concatenate(v) for kk, v in arrs["pooled"].items()}
        res["bdd_unseen"]["pooled_unseen"] = fast_map(pg, pooled_dets, max_dets=500)  # parent metric

        np.savez_compressed(Path(out) / f"dets5b_{tag}.npz",
                            **{f"{v}__{k}": a for v in [*SPLITS, "cityscapes", "pooled"] for k, a in arrs[v].items()})
        (Path(out) / f"stats5b_{tag}.json").write_text(json.dumps(res, indent=2))
        print(f"[heldout] ({TAGS.index(tag) + 1}/{len(TAGS)}) {tag:12s} ({device}, {time.time() - t0:.0f}s) "
              f"pooled={res['bdd_unseen']['pooled_unseen']['mAP50_95']:.2f} "
              f"CS={res['cityscapes_val']['mAP50_95']:.2f}", flush=True)


# ---------------------------------------------------------------- bootstrap


def prepare_bootstrap(views: dict[str, dict], out: Path) -> dict:
    data = {}
    for v in ["pooled", "foggy", "cityscapes"]:
        gt = pooled_view(views) if v == "pooled" else views[v]["gt"]
        anns = defaultdict(list)
        for a in gt["annotations"]:
            anns[int(a["image_id"])].append(a)
        ids = np.asarray([int(im["id"]) for im in gt["images"]], dtype=np.int64)
        dets = {}
        for tag in TAGS:
            z = np.load(out / f"dets5b_{tag}.npz")
            iid = z[f"{v}__image_id"]
            cat, box, score = z[f"{v}__category_id"], z[f"{v}__bbox"], z[f"{v}__score"]
            order = np.argsort(iid, kind="stable")
            sid = iid[order]
            uniq, first = np.unique(sid, return_index=True)
            per = {}
            for k, i in enumerate(uniq.tolist()):
                end = int(first[k + 1]) if k + 1 < len(first) else len(order)
                sel = order[first[k]:end]
                per[i] = (cat[sel], box[sel], score[sel])
            dets[tag] = per
        data[v] = {"images": {int(im["id"]): im for im in gt["images"]}, "ids": ids,
                   "anns": anns, "dets": dets}
    return data


def subset(view: dict, picked: np.ndarray) -> tuple[dict, dict[str, list[dict]]]:
    """COCO gt and per-tag detections for a resampled list of image ids (duplicates kept)."""
    gt = {"images": [], "annotations": [], "categories": CATS}
    dets = {tag: [] for tag in TAGS}
    ann_id = 0
    for k, iid in enumerate(picked.tolist()):
        im = view["images"][iid]
        gt["images"].append({**im, "id": k + 1})
        for a in view["anns"][iid]:
            ann_id += 1
            gt["annotations"].append({**a, "id": ann_id, "image_id": k + 1})
        for tag in TAGS:
            cat, box, score = view["dets"][tag].get(iid, EMPTY)
            for c, b, s in zip(cat.tolist(), box.tolist(), score.tolist()):
                dets[tag].append({"image_id": k + 1, "category_id": c, "bbox": b, "score": s})
    return gt, dets


STATE: dict = {}


def boot_one(rep: int) -> dict:
    rng = np.random.default_rng(10_000 + rep)
    out = {}
    for v, view in STATE["data"].items():
        picked = rng.choice(view["ids"], size=len(view["ids"]), replace=True)
        gt, dets = subset(view, picked)
        per_tag = {tag: fast_map(gt, dets[tag])["mAP50_95"] for tag in TAGS}
        out[v] = {m: float(np.mean([per_tag[f"{m}_s{s}"] for s in range(3)])) for m in METHODS}
    return out


def bootstrap(data: dict) -> dict:
    global STATE
    STATE = {"data": data}
    ctx = mp.get_context("fork")
    t0 = time.time()
    results = []
    with ctx.Pool(4) as pool:
        for r in pool.imap_unordered(boot_one, range(BOOT_REPS)):
            results.append(r)
            if len(results) % 10 == 0:
                print(f"[bootstrap] {len(results)}/{BOOT_REPS} reps, {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > BOOT_BUDGET_S:
                print(f"[bootstrap] budget hit after {len(results)} reps", flush=True)
                pool.terminate()
                break
    summary = {}
    for v in ["pooled", "foggy", "cityscapes"]:
        s = {}
        for a, b in [("dhpsc", "stock"), ("dhpsc", "ctrl"), ("ctrl", "stock")]:
            d = np.array([r[v][a] - r[v][b] for r in results])
            s[f"{a}_minus_{b}"] = {
                "mean": round(float(d.mean()), 3),
                "lo95": round(float(np.percentile(d, 2.5)), 3),
                "hi95": round(float(np.percentile(d, 97.5)), 3),
                "p_gt0": round(float((d > 0).mean()), 3),
            }
        s["method_mean"] = {m: round(float(np.mean([r[v][m] for r in results])), 3) for m in METHODS}
        summary[v] = s
        print(f"[bootstrap] {v:11s} dhpsc-stock {s['dhpsc_minus_stock']['mean']:+.2f} "
              f"[{s['dhpsc_minus_stock']['lo95']:+.2f},{s['dhpsc_minus_stock']['hi95']:+.2f}] "
              f"P>0={s['dhpsc_minus_stock']['p_gt0']:.2f} | dhpsc-ctrl "
              f"{s['dhpsc_minus_ctrl']['mean']:+.2f} "
              f"[{s['dhpsc_minus_ctrl']['lo95']:+.2f},{s['dhpsc_minus_ctrl']['hi95']:+.2f}]", flush=True)
    summary["reps"] = len(results)
    return summary


# ---------------------------------------------------------------- main


def main() -> None:
    import platform

    import torch

    t0 = time.time()
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"[env] commit={os.environ.get('ORX_COMMIT', 'unknown')} python={platform.python_version()} "
          f"torch={torch.__version__} cuda={torch.version.cuda} gpus={gpus}", flush=True)
    print(f"[config] tags={len(TAGS)} views={[*SPLITS, 'cityscapes', 'pooled']} reps={BOOT_REPS} "
          f"boot_maxdets=100 boot_min_score={BOOT_MIN_SCORE} pooled_metric=maxDets500", flush=True)
    out = Path(os.environ.get("ORX_OUTPUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path("/tmp/bench_data")
    ckpt_dir = D.fetch_kaggle(CKPT_REF, data_dir / "raw")
    bdd_root = prep_bdd_unseen(data_dir)
    cs_root = prep_cityscapes_val(data_dir)

    comp = composition(data_dir, bdd_root)

    ngpu = max(1, torch.cuda.device_count())
    print(f"[stats] {len(TAGS)} checkpoints on {ngpu} GPU(s)", flush=True)
    if ngpu >= 2:
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=eval_worker,
                             args=(g, TAGS[g::2], str(ckpt_dir), str(bdd_root), str(cs_root), str(out)))
                 for g in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker exited with {p.exitcode}")
    else:
        eval_worker(0, TAGS, str(ckpt_dir), str(bdd_root), str(cs_root), str(out))

    views = load_views(bdd_root, cs_root)
    boot = bootstrap(prepare_bootstrap(views, out))

    result = {
        "stage": "heldout_stats",
        "parent": "Stage5-HeldOut-ZeroShot (15cb557a)",
        "checkpoints": TAGS,
        "bootstrap_min_score": BOOT_MIN_SCORE,
        "composition": comp,
        "bootstrap": boot,
        "minutes": round((time.time() - t0) / 60.0, 1),
    }
    (out / "stage5b_stats.json").write_text(json.dumps(result, indent=2))
    p, c = boot["pooled"], boot["cityscapes"]
    print(f"[result] {json.dumps({'stage': 'heldout_stats', 'reps': boot['reps'], 'minutes': result['minutes'], 'pooled_shift': round(p['method_mean']['dhpsc'], 2), 'cityscapes_map': round(c['method_mean']['dhpsc'], 2), 'd_dhpsc_stock': p['dhpsc_minus_stock']['mean'], 'ci_lo': p['dhpsc_minus_stock']['lo95'], 'ci_hi': p['dhpsc_minus_stock']['hi95'], 'd_dhpsc_ctrl': p['dhpsc_minus_ctrl']['mean'], 'ci_lo_ctrl': p['dhpsc_minus_ctrl']['lo95'], 'ci_hi_ctrl': p['dhpsc_minus_ctrl']['hi95'], 'p_gt0_ctrl': p['dhpsc_minus_ctrl']['p_gt0']})}", flush=True)


if __name__ == "__main__":
    main()
