"""KITTI raw tracklet GT 로 vlm_cuboid.py 결과(results.json) 정량 평가.

  python kitti_eval.py --results outputs/kitti_0005/results.json \
      --drive data/kitti/2011_09_26/2011_09_26_drive_0005_sync --calib data/kitti/2011_09_26 \
      [--sweep]   # 각도 규약(order/unit) 후보 비교
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

import vlm_cuboid as vc

GT_CLASS = {"Car": "vehicle", "Van": "vehicle", "Truck": "vehicle", "Tram": "vehicle",
            "Pedestrian": "person", "Person_sitting": "person", "Cyclist": "cyclist", "Misc": None}


pred_class = vc.class_of


# ---------------------------------------------------------------- calib / GT
def read_kv(path):
    d = {}
    for line in open(path):
        k, _, v = line.partition(":")
        try:
            d[k] = np.array([float(x) for x in v.split()])
        except ValueError:
            pass
    return d


def load_calib(calib_dir: Path):
    c2c = read_kv(calib_dir / "calib_cam_to_cam.txt")
    v2c = read_kv(calib_dir / "calib_velo_to_cam.txt")
    P2 = c2c["P_rect_02"].reshape(3, 4)
    R0 = c2c["R_rect_00"].reshape(3, 3)
    Tr = np.eye(4)
    Tr[:3, :3] = v2c["R"].reshape(3, 3)
    Tr[:3, 3] = v2c["T"]
    K = P2[:, :3]
    t2 = np.linalg.solve(K, P2[:, 3])  # cam0-rect → cam2-rect 평행이동
    M = np.eye(4)
    M[:3, :3] = R0
    M = M @ Tr
    intr = {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}
    return M, t2, intr


def load_tracklets(xml_path: Path, M, t2, n_frames: int):
    """frame → list of dict(cls, corners(8x3 cam2), occ, trunc, size(l,w,h))."""
    root = ET.parse(xml_path).getroot().find("tracklets")
    per = {i: [] for i in range(n_frames)}
    for tid, it in enumerate(root.findall("item")):
        typ = it.findtext("objectType")
        h, w, l = (float(it.findtext(k)) for k in ("h", "w", "l"))
        f0 = int(it.findtext("first_frame"))
        xs = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2])
        ys = np.array([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2])
        zs = np.array([0, 0, 0, 0, h, h, h, h])
        local = np.stack([xs, ys, zs])
        for k, p in enumerate(it.find("poses").findall("item")):
            fr = f0 + k
            if fr >= n_frames:
                break
            t = np.array([float(p.findtext(a)) for a in ("tx", "ty", "tz")])
            rz = float(p.findtext("rz"))
            R = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
            cv = (R @ local).T + t
            cc = (M @ np.c_[cv, np.ones(8)].T).T[:, :3] + t2
            per[fr].append({"tid": tid, "type": typ, "cls": GT_CLASS.get(typ), "corners": cc,
                            "occ": int(p.findtext("occlusion")), "trunc": int(p.findtext("truncation")),
                            "lwh": (l, w, h)})
    return per


# ---------------------------------------------------------------- geometry metrics
def rect2d(corners, K, W, H):
    if (corners[:, 2] <= 0.1).any():
        return None
    uv = vc.project(corners, K)
    x0, y0 = np.clip(uv.min(0), 0, [W, H])
    x1, y1 = np.clip(uv.max(0), 0, [W, H])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return np.array([x0, y0, x1, y1])


def iou2d(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def bev_poly(corners):
    """camera 좌표 (x, z) 평면 상 footprint. 8 corner 의 convex hull."""
    pts = corners[:, [0, 2]]
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    return Polygon(hull)


def iou3d(ca, cb):
    pa, pb = bev_poly(ca), bev_poly(cb)
    if not pa.is_valid or not pb.is_valid:
        return 0.0, 0.0
    inter_bev = pa.intersection(pb).area
    bev = inter_bev / (pa.area + pb.area - inter_bev + 1e-9)
    ya0, ya1 = ca[:, 1].min(), ca[:, 1].max()
    yb0, yb1 = cb[:, 1].min(), cb[:, 1].max()
    ih = max(0.0, min(ya1, yb1) - max(ya0, yb0))
    va = pa.area * (ya1 - ya0)
    vb = pb.area * (yb1 - yb0)
    inter = inter_bev * ih
    return bev, inter / (va + vb - inter + 1e-9)


def heading_from_corners(c):
    """footprint 의 장축 방향 (camera x-z 평면, rad, mod π)."""
    pts = c[:, [0, 2]] - c[:, [0, 2]].mean(0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    v = vt[0]
    return math.atan2(v[1], v[0]) % math.pi


def ang_diff_pi(a, b):
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


# ---------------------------------------------------------------- evaluation
def evaluate(results, gt, K, W, H, order, unit, max_depth=50.0, iou_thr=0.3):
    stats = {"tp": 0, "fp": 0, "fn": 0, "ignored_pred": 0, "cls_correct": 0, "pairs": []}
    for fr in results["frames"]:
        g_all = gt.get(fr["frame"], [])
        g_valid, g_ign = [], []
        for g in g_all:
            r = rect2d(g["corners"], K, W, H)
            z = g["corners"][:, 2].mean()
            if r is None or g["cls"] is None or z > max_depth or g["trunc"] == 2:
                continue
            g = dict(g, rect=r)
            area = (r[2] - r[0]) * (r[3] - r[1])
            # 완전가림 / 너무 작은 객체는 don't-care
            (g_ign if (g["occ"] == 2 or area < 25 * 25) else g_valid).append(g)
        preds = []
        for d in fr["cuboids"]:
            c = vc.Cuboid(d["label"], d["center"], d["size"], d["angles"])
            corners = vc.cuboid_corners(c, order, unit)
            preds.append({"cub": c, "corners": corners, "rect": rect2d(corners, K, W, H)})
        # 2D 투영 IoU 기반 매칭 (class-agnostic)
        if preds and g_valid:
            C = np.array([[iou2d(p["rect"], g["rect"]) for g in g_valid] for p in preds])
            ri, ci = linear_sum_assignment(-C)
            matched_p, matched_g = set(), set()
            for a, b in zip(ri, ci):
                if C[a, b] >= iou_thr:
                    matched_p.add(a)
                    matched_g.add(b)
                    p, g = preds[a], g_valid[b]
                    bev, i3 = iou3d(p["corners"], g["corners"])
                    pc, gc = p["corners"].mean(0), g["corners"].mean(0)
                    l, w, h = g["lwh"]
                    ps = sorted(p["cub"].size)
                    gs = sorted([l, w, h])
                    stats["pairs"].append({
                        "frame": fr["frame"], "gt_type": g["type"], "pred_label": p["cub"].label,
                        "cls_ok": pred_class(p["cub"].label) == g["cls"],
                        "iou2d": C[a, b], "bev_iou": bev, "iou3d": i3,
                        "z_gt": gc[2], "z_err": pc[2] - gc[2], "center_err": float(np.linalg.norm(pc - gc)),
                        "lat_err": pc[0] - gc[0],
                        "size_rel_err": float(np.mean(np.abs(np.subtract(ps, gs)) / gs)),
                        "heading_err_deg": math.degrees(ang_diff_pi(heading_from_corners(p["corners"]),
                                                                    heading_from_corners(g["corners"])))
                        if g["cls"] == "vehicle" else None,
                        "occ": g["occ"],
                    })
            stats["tp"] += len(matched_g)
            stats["fn"] += len(g_valid) - len(matched_g)
            for a, p in enumerate(preds):
                if a in matched_p:
                    continue
                if any(iou2d(p["rect"], g["rect"]) >= iou_thr for g in g_ign):
                    stats["ignored_pred"] += 1
                else:
                    stats["fp"] += 1
        else:
            stats["fn"] += len(g_valid)
            for p in preds:
                if any(iou2d(p["rect"], g["rect"]) >= iou_thr for g in g_ign):
                    stats["ignored_pred"] += 1
                else:
                    stats["fp"] += 1
    return stats


def summarize(stats):
    P = stats["pairs"]
    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    out = {"TP": tp, "FP": fp, "FN": fn, "ignored_pred": stats["ignored_pred"],
           "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}
    if P:
        arr = lambda k: np.array([p[k] for p in P if p[k] is not None], dtype=float)
        z, ze = arr("z_gt"), arr("z_err")
        out.update({
            "cls_acc": float(np.mean([p["cls_ok"] for p in P])),
            "mean_iou2d_proj": float(arr("iou2d").mean()),
            "mean_bev_iou": float(arr("bev_iou").mean()),
            "mean_iou3d": float(arr("iou3d").mean()),
            "AP-like@3dIoU>=0.25_ratio": float((arr("iou3d") >= 0.25).mean()),
            "AP-like@3dIoU>=0.5_ratio": float((arr("iou3d") >= 0.5).mean()),
            "depth_abs_err_m": float(np.abs(ze).mean()),
            "depth_rel_err": float((np.abs(ze) / z).mean()),
            "depth_bias_m": float(ze.mean()),
            "center_err_m": float(arr("center_err").mean()),
            "center_err<2m_ratio": float((arr("center_err") < 2).mean()),
            "size_rel_err": float(arr("size_rel_err").mean()),
        })
        he = arr("heading_err_deg")
        if len(he):
            out["vehicle_heading_err_deg_mean"] = float(he.mean())
            out["vehicle_heading_err<30deg_ratio"] = float((he < 30).mean())
        # 거리 구간별 깊이 오차
        bins = [(0, 10), (10, 20), (20, 30), (30, 50)]
        out["depth_abs_err_by_range"] = {f"{a}-{b}m": (float(np.abs(ze[(z >= a) & (z < b)]).mean()),
                                                       int(((z >= a) & (z < b)).sum()))
                                         for a, b in bins if ((z >= a) & (z < b)).any()}
        by = {}
        for p in P:
            by.setdefault(p["gt_type"], []).append(p["iou3d"])
        out["mean_iou3d_by_gt_type"] = {k: (float(np.mean(v)), len(v)) for k, v in by.items()}
    return out


def render_with_gt(results, gt, K, frames_dir, out_dir, img_dir, order, unit):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(img_dir).iterdir())
    for fr in results["frames"]:
        img = cv2.imread(str(files[fr["frame"]]))
        cubs = [vc.Cuboid.from_dict(d) for d in fr["cuboids"]]
        vc.ANGLE_CONV.update(order=order, unit=unit)
        vis = vc.draw_cuboids(img, cubs, K, gt=[g["corners"] for g in gt.get(fr["frame"], [])
                                               if g["cls"] and g["trunc"] != 2])
        cv2.putText(vis, f"frame {fr['frame']}  pred=color  GT=gray", (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{fr['frame']:06d}.jpg"), vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--drive", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--order", default="pyr")
    ap.add_argument("--unit", default="pi")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()

    res = json.load(open(a.results))
    drive = Path(a.drive)
    img_dir = drive / "image_02" / "data"
    n = len(list(img_dir.iterdir()))
    W, H = cv2.imread(str(next(img_dir.iterdir()))).shape[1::-1]
    M, t2, K = load_calib(Path(a.calib))
    gt = load_tracklets(drive / "tracklet_labels.xml", M, t2, n)

    report = {}
    convs = [(o, u) for o in ("pyr", "rpy") for u in ("rad", "deg", "pi")] if a.sweep else [(a.order, a.unit)]
    for o, u in convs:
        s = summarize(evaluate(res, gt, K, W, H, o, u))
        report[f"{o}/{u}"] = s
        print(f"== angle order={o} unit={u}")
        print(json.dumps(s, indent=1))
    out = Path(a.results).parent
    json.dump(report, open(out / "kitti_metrics.json", "w"), indent=1)
    if a.render:
        best = max(report, key=lambda k: report[k].get("mean_iou3d", 0))
        o, u = best.split("/")
        render_with_gt(res, gt, K, None, out / "frames_gt", img_dir, o, u)
        print("rendered with", best)


if __name__ == "__main__":
    main()
