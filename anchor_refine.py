"""저장된 results.json(--anchor2d 로 생성, cuboids_raw + boxes2d 포함)에 2D 앵커 보정 변형을 오프라인 재적용.

  python anchor_refine.py --results outputs/K7/results.json --out outputs/K7_v_wd1 --w-depth 1 [--require-2d] [--fill-missing] [--render]
  --none : 보정 없이 raw 3D 그대로 (기준선)
"""
import argparse
import copy
import json
from pathlib import Path

import cv2

import anchor
import vlm_cuboid as vc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-depth", type=float, default=3.0)
    ap.add_argument("--require-2d", action="store_true")
    ap.add_argument("--fill-missing", action="store_true")
    ap.add_argument("--none", action="store_true")
    ap.add_argument("--frames-dir", help="렌더링용 원본 이미지 폴더(이미지 시퀀스 입력일 때)")
    a = ap.parse_args()

    res = json.load(open(a.results))
    K = res["summary"]["intrinsics"]
    out = copy.deepcopy(res)
    W = H = None
    if a.frames_dir:
        files = sorted(Path(a.frames_dir).iterdir())
        H, W = cv2.imread(str(files[0])).shape[:2]
    tot = {"matched": 0, "dropped_3d_only": 0, "filled_from_2d": 0}
    for fr in out["frames"]:
        cubs = [vc.Cuboid.from_dict(d) for d in fr["cuboids_raw"]]
        if a.none:
            fr["cuboids"] = fr["cuboids_raw"]
            continue
        boxes = [anchor.Box2D(b["label"], __import__("numpy").array(b["xyxy"])) for b in fr["boxes2d"]]
        w, h = (W, H) if W else (res["summary"].get("width"), res["summary"].get("height"))
        new, st = anchor.apply(cubs, boxes, K, w, h, a.w_depth, a.require_2d, a.fill_missing)
        fr["cuboids"] = [c.to_dict() for c in new]
        fr["anchor_stats"] = st
        for k in tot:
            tot[k] += st[k]
    out["summary"]["offline_variant"] = {"w_depth": a.w_depth, "require_2d": a.require_2d,
                                         "fill_missing": a.fill_missing, "none": a.none, **tot}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "results.json", "w"), indent=1, ensure_ascii=False)
    print(a.out, out["summary"]["offline_variant"])


if __name__ == "__main__":
    main()
