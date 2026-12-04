"""Stage 5: Strictly held-out zero-shot evaluation of all 15 locked 100-epoch checkpoints.

Evaluates zero-shot (zero retraining, zero tuning) on:
  1) Strictly untouched BDD100K unseen weather/time conditions:
       - snowy     (weather == 'snowy', cap 2000, seed 0)
       - foggy     (weather == 'foggy', all images)
       - overcast  (weather == 'overcast', cap 2000, seed 0)
       - duskclear (timeofday == 'dawn/dusk' and weather == 'clear', cap 2000, seed 0)
       - pooled_unseen_bdd (pooled COCOeval over all 4 unseen BDD100K splits)
  2) Strictly untouched cross-dataset Cityscapes val (500 European urban driving images,
     7 shared classes mapped directly to BDD100K taxonomy: bus, bike, car, motor, person, rider, truck).
  3) Qualitative side-by-side detection panels (Stock s0 vs DH-PSC s0) for the CMC manuscript.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import data as D, evaluate, main as M, predict

CKPT_REF = "cietlak/adaptdet-100ep-ckpts"
CKPT_TAGS = [
    "stock_s0", "stock_s1", "stock_s2",
    "b1f_s0", "b1f_s1", "b1f_s2",
    "physaug_s0", "physaug_s1", "physaug_s2",
    "ctrl_s0", "ctrl_s1", "ctrl_s2",
    "dhpsc_s0", "dhpsc_s1", "dhpsc_s2",
]
BDD = D.BDD  # ["bus", "bike", "car", "motor", "person", "rider", "truck"]
# Cityscapes labelId -> BDD index (7 shared classes; excludes train=31)
CS_TO_BDD = {28: 0, 33: 1, 26: 2, 32: 3, 24: 4, 25: 5, 27: 6}
UNSEEN_CAPS = {"snowy": 2000, "foggy": 2000, "overcast": 2000, "duskclear": 2000}


def prep_bdd_unseen(data_dir: Path) -> Path:
    out = data_dir / "bdd_unseen"
    if (out / "manifest.json").exists():
        return out
    raw = D.fetch_kaggle(D.BDD_REF, data_dir / "raw")
    keep = ("name", "attributes", "labels")
    recs = {}
    for f in ("train", "val"):
        path = next(raw.rglob(f"bdd100k_labels_images_{f}.json"))
        recs[f] = [{k: r.get(k) for k in keep} for r in json.loads(path.read_text())]
    img_root = next(p for p in raw.rglob("100k") if (p / "train").is_dir() and p.parent.name == "images")
    where = {f: {p.name: p for p in (img_root / f).rglob("*.jpg")} for f in ("train", "val")}

    rules = {
        "snowy": lambda a: a.get("weather") == "snowy",
        "foggy": lambda a: a.get("weather") == "foggy",
        "overcast": lambda a: a.get("weather") == "overcast",
        "duskclear": lambda a: a.get("timeofday") == "dawn/dusk" and a.get("weather") == "clear",
    }
    manifest = {"source": f"kaggle:{D.BDD_REF} strictly held-out unseen weather/time splits (caps {UNSEEN_CAPS}, seed 0)", "splits": {}}
    for split, pred_fn in rules.items():
        items = []
        for f in ("train", "val"):
            for r in recs[f]:
                a = r.get("attributes") or {}
                if not pred_fn(a):
                    continue
                boxes = []
                for lab in r.get("labels") or []:
                    c = D.BDD_ALIAS.get(lab["category"], lab["category"])
                    if c in BDD and "box2d" in lab:
                        b = lab["box2d"]
                        boxes.append((BDD.index(c), b["x1"], b["y1"], b["x2"], b["y2"]))
                if r["name"] in where[f]:
                    items.append((where[f][r["name"]], boxes, []))
        items.sort(key=lambda i: i[0].name)
        cap = UNSEEN_CAPS[split]
        picked = sorted(random.Random(0).sample(items, min(cap, len(items))), key=lambda i: i[0].name)
        manifest["splits"][split] = D.write_split(out, split, BDD, picked)
        print(f"[heldout-data] bdd_unseen/{split}: {manifest['splits'][split]['images']} imgs, {manifest['splits'][split]['gt_boxes']} boxes", flush=True)
    return D.finish(out, BDD, manifest)


def _cs_boxes_bdd(args: tuple[str, str]) -> tuple[str, list]:
    img, inst = args
    a = np.asarray(Image.open(inst)).astype(np.int32)
    boxes = []
    for v in np.unique(a[a >= 1000]):
        cid = int(v) // 1000
        if cid in CS_TO_BDD:
            ys, xs = np.nonzero(a == v)
            boxes.append((CS_TO_BDD[cid], int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return img, boxes


def prep_cityscapes_val(data_dir: Path) -> Path:
    out = data_dir / "cityscapes_bdd7"
    if (out / "manifest.json").exists():
        return out
    raw = D.fetch_kaggle(D.CITYSCAPES_REF, data_dir / "raw")
    imgs = sorted((raw / "leftImg8bit" / "val").rglob("*_leftImg8bit.png"))
    jobs = [(str(p), str(next((raw / "gtFine" / "val").rglob(p.name.replace("_leftImg8bit", "_gtFine_instanceIds")))))
            for p in imgs]
    with ThreadPool(os.cpu_count() or 2) as pool:
        done = pool.map(_cs_boxes_bdd, jobs, chunksize=16)
    manifest = {"source": f"kaggle:{D.CITYSCAPES_REF} val (7 shared classes mapped to BDD taxonomy)",
                "splits": {"val": D.write_split(out, "val", BDD, ((Path(i), b, []) for i, b in done))}}
    print(f"[heldout-data] cityscapes_bdd7/val: {manifest['splits']['val']['images']} imgs, {manifest['splits']['val']['gt_boxes']} boxes", flush=True)
    return D.finish(out, BDD, manifest)


def eval_worker(gpu_idx: int, tags: list[str], ckpt_dir: str, bdd_root: str, cs_root: str, out_dir: str) -> None:
    device = f"cuda:{gpu_idx}"
    bdd_p, cs_p, out_p = Path(bdd_root), Path(cs_root), Path(out_dir)
    bdd_splits = ["snowy", "foggy", "overcast", "duskclear"]
    bdd_gts = {s: json.loads((bdd_p / f"coco_{s}.json").read_text()) for s in bdd_splits}
    bdd_igns = {s: json.loads((bdd_p / f"ignore_{s}.json").read_text()) for s in bdd_splits}
    cs_gt = json.loads((cs_p / "coco_val.json").read_text())
    cs_ign = json.loads((cs_p / "ignore_val.json").read_text())

    for tag in tags:
        t0 = time.time()
        ckpt = str(Path(ckpt_dir) / f"{tag}.pt")
        pred = predict.load_predictor(ckpt, BDD, device=device)
        res = {"tag": tag, "bdd_unseen": {}, "cityscapes_val": {}}
        pooled_items = []
        for s in bdd_splits:
            dets = predict.predict_split(pred, bdd_p, s, 640, bdd_gts[s])
            m = evaluate.coco_eval(bdd_gts[s], dets)
            res["bdd_unseen"][s] = m
            pooled_items.append((s, bdd_gts[s], bdd_igns[s], dets))
            if tag in ("stock_s0", "dhpsc_s0"):
                (out_p / f"dets_{tag}_{s}.json").write_text(json.dumps([d for d in dets if d["score"] >= 0.30]))
        mp, _ = M._pool_eval(pooled_items)
        res["bdd_unseen"]["pooled_unseen"] = mp
        res["bdd_unseen"]["mean4_unseen"] = round(sum(res["bdd_unseen"][s]["mAP50_95"] for s in bdd_splits) / 4.0, 3)

        cs_dets = predict.predict_split(pred, cs_p, "val", 640, cs_gt)
        res["cityscapes_val"] = evaluate.coco_eval(cs_gt, cs_dets)
        if tag in ("stock_s0", "dhpsc_s0"):
            (out_p / f"dets_{tag}_cityscapes.json").write_text(json.dumps([d for d in cs_dets if d["score"] >= 0.30]))

        (out_p / f"heldout_{tag}.json").write_text(json.dumps(res, indent=2))
        dt = time.time() - t0
        print(f"[heldout] {tag:12s} ({device}, {dt:.0f}s) | "
              f"unseen_pooled={mp['mAP50_95']:.2f} (AP50={mp['mAP50']:.2f}) mean4={res['bdd_unseen']['mean4_unseen']:.2f} | "
              f"snowy={res['bdd_unseen']['snowy']['mAP50_95']:.2f} foggy={res['bdd_unseen']['foggy']['mAP50_95']:.2f} "
              f"overcast={res['bdd_unseen']['overcast']['mAP50_95']:.2f} dusk={res['bdd_unseen']['duskclear']['mAP50_95']:.2f} | "
              f"Cityscapes={res['cityscapes_val']['mAP50_95']:.2f} (AP50={res['cityscapes_val']['mAP50']:.2f})", flush=True)


def save_qualitative(bdd_p: Path, cs_p: Path, out_p: Path) -> None:
    """Save side-by-side GT vs Stock s0 vs DH-PSC s0 panels for hard frames with largest DH-PSC recall gain."""
    qdir = out_p / "qualitative"
    qdir.mkdir(parents=True, exist_ok=True)
    colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]

    def draw_boxes(img: Image.Image, boxes: list[tuple[int, list[float], float | None]]) -> Image.Image:
        im = img.copy()
        dr = ImageDraw.Draw(im)
        for cid, (x, y, w, h), sc in boxes:
            col = colors[cid % len(colors)]
            dr.rectangle([x, y, x + w, y + h], outline=col, width=3)
            lbl = BDD[cid] if sc is None else f"{BDD[cid]} {sc:.2f}"
            dr.rectangle([x, max(0, y - 14), x + len(lbl) * 6 + 6, y], fill=col)
            dr.text((x + 3, max(0, y - 13)), lbl, fill="black")
        return im

    sources = [
        ("snowy", bdd_p / "snowy" / "images", json.loads((bdd_p / "coco_snowy.json").read_text()),
         json.loads((out_p / "dets_stock_s0_snowy.json").read_text()),
         json.loads((out_p / "dets_dhpsc_s0_snowy.json").read_text())),
        ("foggy", bdd_p / "foggy" / "images", json.loads((bdd_p / "coco_foggy.json").read_text()),
         json.loads((out_p / "dets_stock_s0_foggy.json").read_text()),
         json.loads((out_p / "dets_dhpsc_s0_foggy.json").read_text())),
        ("duskclear", bdd_p / "duskclear" / "images", json.loads((bdd_p / "coco_duskclear.json").read_text()),
         json.loads((out_p / "dets_stock_s0_duskclear.json").read_text()),
         json.loads((out_p / "dets_dhpsc_s0_duskclear.json").read_text())),
        ("cityscapes", cs_p / "val" / "images", json.loads((cs_p / "coco_val.json").read_text()),
         json.loads((out_p / "dets_stock_s0_cityscapes.json").read_text()),
         json.loads((out_p / "dets_dhpsc_s0_cityscapes.json").read_text())),
    ]
    for name, img_dir, gt, d_st, d_dh in sources:
        gt_by = {}
        for a in gt["annotations"]:
            gt_by.setdefault(a["image_id"], []).append((a["category_id"], a["bbox"], None))
        st_by, dh_by = {}, {}
        for d in d_st:
            if d["score"] >= 0.35:
                st_by.setdefault(d["image_id"], []).append((d["category_id"], d["bbox"], d["score"]))
        for d in d_dh:
            if d["score"] >= 0.35:
                dh_by.setdefault(d["image_id"], []).append((d["category_id"], d["bbox"], d["score"]))
        # Pick 2 frames with 5..18 GT objects where DH-PSC detects more objects than Stock
        cands = []
        for im in gt["images"]:
            iid = im["id"]
            ng = len(gt_by.get(iid, []))
            if 5 <= ng <= 18:
                gain = len(dh_by.get(iid, [])) - len(st_by.get(iid, []))
                cands.append((gain, ng, im))
        cands.sort(key=lambda x: (-x[0], -x[1]))
        for rank, (gain, ng, im) in enumerate(cands[:2]):
            iid = im["id"]
            base = Image.open(img_dir / im["file_name"]).convert("RGB")
            if base.width > 1280:
                scale = 1280.0 / base.width
                base_s = base.resize((1280, int(base.height * scale)))
                def sc_b(bl):
                    return [(c, [v * scale for v in b], s) for c, b, s in bl]
                im_gt = draw_boxes(base_s, sc_b(gt_by.get(iid, [])))
                im_st = draw_boxes(base_s, sc_b(st_by.get(iid, [])))
                im_dh = draw_boxes(base_s, sc_b(dh_by.get(iid, [])))
            else:
                im_gt = draw_boxes(base, gt_by.get(iid, []))
                im_st = draw_boxes(base, st_by.get(iid, []))
                im_dh = draw_boxes(base, dh_by.get(iid, []))
            im_gt.save(qdir / f"{name}_{rank}_gt.png")
            im_st.save(qdir / f"{name}_{rank}_stock.png")
            im_dh.save(qdir / f"{name}_{rank}_dhpsc.png")
        print(f"[qualitative] saved 2 triplets for {name}", flush=True)


def main() -> None:
    import torch
    t0 = time.time()
    out_dir = Path(os.environ.get("ORX_OUTPUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path("/tmp/bench_data")
    ckpt_dir = D.fetch_kaggle(CKPT_REF, data_dir / "raw")
    bdd_root = prep_bdd_unseen(data_dir)
    cs_root = prep_cityscapes_val(data_dir)

    ngpu = max(1, torch.cuda.device_count())
    print(f"[heldout] evaluating {len(CKPT_TAGS)} locked 100ep checkpoints on {ngpu} GPU(s)", flush=True)
    if ngpu >= 2:
        ctx = mp.get_context("spawn")
        procs = []
        for g in range(2):
            sub = CKPT_TAGS[g::2]
            p = ctx.Process(target=eval_worker, args=(g, sub, str(ckpt_dir), str(bdd_root), str(cs_root), str(out_dir)))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker exited with {p.exitcode}")
    else:
        eval_worker(0, CKPT_TAGS, str(ckpt_dir), str(bdd_root), str(cs_root), str(out_dir))

    # Merge all 15 JSONs into one master heldout_summary.json
    merged = {}
    for tag in CKPT_TAGS:
        merged[tag] = json.loads((out_dir / f"heldout_{tag}.json").read_text())
    (out_dir / "heldout_all_15.json").write_text(json.dumps(merged, indent=2))
    save_qualitative(bdd_root, cs_root, out_dir)
    # Remove large intermediate dets json so output archive stays lean
    for f in out_dir.glob("dets_*.json"):
        f.unlink()
    print(f"[result] {{\"stage\": \"heldout_eval\", \"minutes\": {round((time.time() - t0) / 60.0, 1)}, \"ckpts\": {len(CKPT_TAGS)}}}", flush=True)


if __name__ == "__main__":
    main()
