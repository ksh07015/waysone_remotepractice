"""속성 질의 평가 (수동 정답).

  # 1) 후보 crop 시트 생성 (검증 전 후보 전체 + p_yes) → 사람이 보고 정답 라벨 작성
  python attr_eval.py sheet --results outputs/V1_pbc_white_car/results.json --video data/person-bicycle-car-detection.mp4

  # 2) 평가: labels.json 의 후보별 정답(1/0) + 프레임별 대상 존재 정보로 정밀도/재현율 계산
  python attr_eval.py eval --labels outputs/manual_gt/labels.json

labels.json 형식:
  {"<run>": {"results": "...", "present": [프레임 번호...], "ignore": [프레임...],
             "cand": {"<frame>:<i>": 1 | 0}}}   # cand 에 없는 후보는 0 (오답) 으로 간주
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import verify
import vlm_cuboid as vc


def frames_of(res, video):
    want = {f["frame"] for f in res["frames"]}
    p = Path(video)
    if p.is_dir():
        files = sorted(p.iterdir())
        return {i: cv2.imread(str(files[i])) for i in want}
    cap, i, out = cv2.VideoCapture(str(p)), 0, {}
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = im
        i += 1
    return out


def candidates(fr):
    return fr.get("cuboids_preverify", fr["cuboids"])


def cmd_sheet(a):
    res = json.load(open(a.results))
    s = res["summary"]
    K, W, H = s["intrinsics"], s["width"], s["height"]
    imgs = frames_of(res, a.video)
    tiles = []
    for fr in res["frames"]:
        for i, d in enumerate(candidates(fr)):
            c = vc.Cuboid.from_dict(d)
            xy = verify.crop_box(c, K, W, H)
            patch = None if xy is None else verify.crop(imgs[fr["frame"]], xy, margin=0.6)
            t = np.zeros((170, 170, 3), np.uint8)
            if patch is not None:
                h, w = patch.shape[:2]
                sc = 150 / max(h, w)
                pr = cv2.resize(patch, (max(1, int(w * sc)), max(1, int(h * sc))))
                t[20:20 + pr.shape[0], 10:10 + pr.shape[1]] = pr
            p = d.get("p_yes")
            col = (0, 255, 0) if (p is not None and p >= 0.5) else (0, 0, 255)
            cv2.putText(t, f"{fr['frame']}:{i} p={p if p is None else round(p, 2)}", (2, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            tiles.append(t)
    if not tiles:
        print("no candidates")
        return
    cols = 10
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    g = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = Path(a.results).parent / "candidates.jpg"
    cv2.imwrite(str(out), g)
    print(out, len(tiles))


def metrics(fr_list, spec, thr):
    present, ignore = set(spec["present"]), set(spec.get("ignore", []))
    lab = spec.get("cand", {})
    tp = fp = 0
    hit = set()
    for fr in fr_list:
        if fr["frame"] in ignore:
            continue
        for i, d in enumerate(candidates(fr)):
            p = d.get("p_yes")
            if thr is not None and (p is None or p < thr):
                continue
            if lab.get(f"{fr['frame']}:{i}", 0):
                tp += 1
                hit.add(fr["frame"])
            else:
                fp += 1
    pres = [f for f in present if f not in ignore]
    return {"kept": tp + fp, "TP": tp, "FP": fp, "precision": tp / max(1, tp + fp),
            "frame_recall": len(hit & set(pres)) / max(1, len(pres)), "n_present_frames": len(pres)}


def kitti_autolabel(res, kspec):
    """KITTI: 대상 tracklet(tid)이 보이는 프레임 = present, 후보의 2D 박스가 대상과 IoU>=0.3 이면 정답."""
    import kitti_eval as ke
    drive = Path(kspec["drive"])
    n = len(list((drive / "image_02" / "data").iterdir()))
    M, t2, K = ke.load_calib(Path(kspec["calib"]))
    gt = ke.load_tracklets(drive / "tracklet_labels.xml", M, t2, n)
    s = res["summary"]
    W, H = s["width"], s["height"]
    present, ignore, cand = [], [], {}
    for fr in res["frames"]:
        tg = [g for g in gt[fr["frame"]] if g["tid"] == kspec["tid"]]
        r = ke.rect2d(tg[0]["corners"], K, W, H) if tg else None
        if r is not None and tg[0]["trunc"] != 2:
            (ignore if tg[0]["occ"] == 2 else present).append(fr["frame"])
        for i, d in enumerate(candidates(fr)):
            c = vc.Cuboid.from_dict(d)
            xy = verify.crop_box(c, s["intrinsics"], W, H)
            cand[f"{fr['frame']}:{i}"] = int(r is not None and xy is not None and ke.iou2d(xy, r) >= 0.3)
    return {"present": present, "ignore": ignore, "cand": cand}


def cmd_eval(a):
    L = json.load(open(a.labels))
    report = {}
    for run, spec in L.items():
        res = json.load(open(spec["results"]))
        if "kitti" in spec:
            spec = {**spec, **kitti_autolabel(res, spec["kitti"])}
        r = {"no_verify": metrics(res["frames"], spec, None)}
        for t in (0.3, 0.5, 0.7, 0.9):
            r[f"verify@{t}"] = metrics(res["frames"], spec, t)
        report[run] = r
        print(run)
        for k, v in r.items():
            print(f"  {k:12s} kept={v['kept']:3d} TP={v['TP']:3d} FP={v['FP']:3d} "
                  f"prec={v['precision']:.2f} frame_recall={v['frame_recall']:.2f} (/{v['n_present_frames']})")
    json.dump(report, open(Path(a.labels).parent / "attr_metrics.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sheet")
    s.add_argument("--results", required=True)
    s.add_argument("--video", required=True)
    e = sp.add_parser("eval")
    e.add_argument("--labels", required=True)
    a = ap.parse_args()
    {"sheet": cmd_sheet, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
