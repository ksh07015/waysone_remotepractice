"""2D 앵커 보정: VLM 2D grounding 박스에 3D cuboid 투영이 맞도록 위치(X, Y, Z)를 최적화.

- match(): 투영 사각형 ↔ 2D 박스 Hungarian 매칭 (클래스 호환 + IoU/중심거리 게이트)
- refine(): 크기·회전은 고정, 평행이동만 최적화.
    잔차 = (투영 사각형 변 − 2D 박스 변) / 박스크기  [이미지 경계에 잘린 변은 제외]
         + w_depth · log(Z / Z_vlm)                   [VLM 깊이에서 벗어나는 것에 대한 사전항]
  w_depth=inf 이면 Z 고정 (이미지 평면 방향 이동만).
- fill_missing(): 2D 로만 찾은 객체를 클래스 사전크기로 cuboid 생성.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

import vlm_cuboid as vc

# 클래스별 사전 크기 (x_size=길이, y_size=높이, z_size=폭) — KITTI 평균 근사
PRIOR_SIZE = {"vehicle": [4.2, 1.6, 1.8], "person": [0.6, 1.7, 0.6], "cyclist": [1.7, 1.7, 0.6]}
# 사전 각도 [pitch, yaw, roll] (× π) : 차량은 진행방향이 광축과 평행(yaw=90°)한 경우가 가장 흔함
PRIOR_ANGLES = {"vehicle": [0.0, 0.5, 0.0], "person": [0.0, 0.0, 0.0], "cyclist": [0.0, 0.5, 0.0]}


@dataclass
class Box2D:
    label: str
    xyxy: np.ndarray  # pixel
    query: str = ""


def parse_boxes2d(items: list, W: int, H: int) -> list[Box2D]:
    """Qwen3-VL bbox_2d 는 0~1000 상대좌표."""
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        b = it.get("bbox_2d")
        if not isinstance(b, list) or len(b) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in b)
        except (TypeError, ValueError):
            continue
        xyxy = np.array([x0 / 1000 * W, y0 / 1000 * H, x1 / 1000 * W, y1 / 1000 * H])
        if xyxy[2] - xyxy[0] < 2 or xyxy[3] - xyxy[1] < 2:
            continue
        lab = str(it.get("label", "object"))
        if any(o.label == lab and iou(o.xyxy, xyxy) > 0.9 for o in out):  # 반복 출력 제거
            continue
        out.append(Box2D(lab, xyxy))
    return out


def nms(boxes: list, thr: float = 0.6) -> list:
    """하위 질의 간 2D 박스 중복 제거: 클래스 호환(사람/자전거 혼동 포함)이고 IoU>=thr 이면 먼저 나온 것만 유지."""
    keep = []
    for b in boxes:
        if any(compatible(k.label, b.label) and iou(k.xyxy, b.xyxy) >= thr for k in keep):
            continue
        keep.append(b)
    return keep


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def proj_rect(corners: np.ndarray, K: dict) -> np.ndarray | None:
    if (corners[:, 2] <= 0.1).any():
        return None
    uv = vc.project(corners, K)
    return np.array([*uv.min(0), *uv.max(0)])


def clip(r, W, H):
    return np.array([np.clip(r[0], 0, W), np.clip(r[1], 0, H), np.clip(r[2], 0, W), np.clip(r[3], 0, H)])


def compatible(a: str, b: str) -> bool:
    ca, cb = vc.class_of(a), vc.class_of(b)
    if "other" in (ca, cb):
        return True
    if {ca, cb} <= {"person", "cyclist"}:  # 보행자/자전거 라벨 혼동 허용
        return True
    return ca == cb


def match(cubs: list, boxes: list[Box2D], K: dict, W: int, H: int):
    """returns list of (cub_idx, box_idx)."""
    if not cubs or not boxes:
        return []
    BIG = 1e3
    C = np.full((len(cubs), len(boxes)), BIG)
    for i, c in enumerate(cubs):
        r = proj_rect(vc.cuboid_corners(c), K)
        if r is None:
            continue
        rc = clip(r, W, H)
        for j, b in enumerate(boxes):
            if not compatible(c.label, b.label):
                continue
            ov = iou(rc, b.xyxy)
            diag = math.hypot(b.xyxy[2] - b.xyxy[0], b.xyxy[3] - b.xyxy[1])
            d = math.hypot((rc[0] + rc[2] - b.xyxy[0] - b.xyxy[2]) / 2, (rc[1] + rc[3] - b.xyxy[1] - b.xyxy[3]) / 2)
            if ov >= 0.1 or d < 0.5 * diag:
                C[i, j] = 1 - ov + 0.5 * d / diag
    ri, ci = linear_sum_assignment(C)
    return [(a, b) for a, b in zip(ri, ci) if C[a, b] < BIG]


def refine(c: "vc.Cuboid", box: Box2D, K: dict, W: int, H: int, w_depth: float = 3.0,
           border: float = 3.0) -> "vc.Cuboid":
    """크기·회전 고정, 중심 평행이동만 최적화한 새 Cuboid 반환."""
    b = box.xyxy
    s = max(b[2] - b[0], b[3] - b[1])
    # 이미지 경계에 닿은 2D 박스 변은 실제 객체 경계가 아니므로 제외
    use = np.array([b[0] > border, b[1] > border, b[2] < W - border, b[3] < H - border])
    if use.sum() < 2:
        return c
    base = vc.cuboid_corners(vc.Cuboid(c.label, [0.0, 0.0, 0.0], c.size, c.angles))
    X0, Y0, Z0 = c.center
    fix_z = math.isinf(w_depth)

    def rect_at(X, Y, Z):
        pts = base + np.array([X, Y, Z])
        z = np.clip(pts[:, 2], 1e-2, None)
        u = K["fx"] * pts[:, 0] / z + K["cx"]
        v = K["fy"] * pts[:, 1] / z + K["cy"]
        return np.array([u.min(), v.min(), u.max(), v.max()])

    def resid(p):
        X, Y, Z = (p[0], p[1], Z0) if fix_z else p
        r = (rect_at(X, Y, Z) - b)[use] / s
        if not fix_z and w_depth > 0:
            r = np.append(r, w_depth * math.log(max(Z, 0.1) / Z0))
        return r

    x0 = [X0, Y0] if fix_z else [X0, Y0, Z0]
    lb = [-np.inf, -np.inf] if fix_z else [-np.inf, -np.inf, 0.5]
    try:
        sol = least_squares(resid, x0, bounds=(lb, [np.inf] * len(x0)), loss="soft_l1", f_scale=0.1)
    except ValueError:
        return c
    X, Y, Z = (sol.x[0], sol.x[1], Z0) if fix_z else sol.x
    return vc.Cuboid(c.label, [float(X), float(Y), float(Z)], c.size, c.angles, raw=c.raw, track_id=c.track_id)


def from_box(box: Box2D, K: dict, W: int, H: int) -> "vc.Cuboid | None":
    """2D 박스만 있는 객체 → 클래스 사전 크기 cuboid. 깊이는 박스 높이로 초기화 후 refine."""
    cls = vc.class_of(box.label)
    if cls not in PRIOR_SIZE:
        return None
    size, ang = PRIOR_SIZE[cls], PRIOR_ANGLES[cls]
    b = box.xyxy
    bh = b[3] - b[1]
    Z = K["fy"] * size[1] / max(bh, 1.0)
    u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    X, Y = (u - K["cx"]) * Z / K["fx"], (v - K["cy"]) * Z / K["fy"]
    c = vc.Cuboid(box.label, [X, Y, Z], list(size), list(ang))
    return refine(c, box, K, W, H, w_depth=0.0)


def gate(c: "vc.Cuboid", box: Box2D, K: dict, W: int, H: int) -> float:
    """원시 cuboid 투영과 2D 박스의 정합 점수 (match() 와 같은 게이트). 통과 못하면 -1."""
    r = proj_rect(vc.cuboid_corners(c), K)
    if r is None or not (0.5 < c.center[2] < 150) or not all(0.2 < s < 25 for s in c.size):
        return -1.0
    rc, b = clip(r, W, H), box.xyxy
    ov = iou(rc, b)
    diag = math.hypot(b[2] - b[0], b[3] - b[1])
    d = math.hypot((rc[0] + rc[2] - b[0] - b[2]) / 2, (rc[1] + rc[3] - b[1] - b[3]) / 2)
    return ov - 0.5 * d / diag if (ov >= 0.1 or d < 0.5 * diag) else -1.0


def apply(cubs: list, boxes: list[Box2D], K: dict, W: int, H: int, w_depth: float = 3.0,
          require_2d: bool = False, fill_missing: bool = False, guided_fn=None):
    """returns (new cuboids, stats). 각 cuboid 에 source 속성 부여.

    guided_fn(list[Box2D]) -> list[list[Cuboid]]: 3D 가 없는 2D 박스마다 VLM 에 박스를 지정해 3D 를 재질의.
    후보 중 게이트를 통과하고 2D 박스와 가장 잘 맞는 것을 refine. 실패 시 fill_missing 이면 사전크기 cuboid.
    """
    pairs = match(cubs, boxes, K, W, H)
    mc = {a: b for a, b in pairs}
    out, n_drop, n_fill, n_guided, n_guided_fail = [], 0, 0, 0, 0
    for i, c in enumerate(cubs):
        if i in mc:
            n = refine(c, boxes[mc[i]], K, W, H, w_depth)
            n.source, n.query, n.box2d = "3d+2d", c.query, boxes[mc[i]].xyxy.tolist()
            out.append(n)
        elif require_2d:
            n_drop += 1
        else:
            c.source = "3d"
            out.append(c)
    matched_b = set(mc.values())
    unmatched = [b for j, b in enumerate(boxes) if j not in matched_b]
    guided = guided_fn(unmatched) if (guided_fn and unmatched) else [[] for _ in unmatched]
    for b, gs in zip(unmatched, guided):
        n = None
        if gs:
            sc = [gate(g, b, K, W, H) for g in gs]
            k = int(np.argmax(sc))
            if sc[k] > -1:
                n, src = refine(gs[k], b, K, W, H, w_depth), "2d->3d"
                n_guided += 1
            else:
                n_guided_fail += 1
        if n is None and fill_missing:
            n, src = from_box(b, K, W, H), "2d"
            n_fill += n is not None
        if n is not None:
            n.source, n.query, n.box2d = src, b.query, b.xyxy.tolist()
            if n.label == "object" or not n.label:
                n.label = b.label
            out.append(n)
    return out, {"matched": len(pairs), "dropped_3d_only": n_drop, "filled_from_2d": n_fill,
                 "guided_3d": n_guided, "guided_3d_rejected": n_guided_fail,
                 "n_2d": len(boxes), "n_3d": len(cubs)}
