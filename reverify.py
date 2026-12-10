"""저장된 검증 전 후보(cuboids_preverify)에 현재 verify.py 프롬프트로 재검증 (3D/2D 재추론 없음).

  python reverify.py --results outputs/K8_kitti_guided/results.json --video <영상|이미지폴더> --out outputs/K8r
"""
import argparse
import copy
import json
from pathlib import Path

import attr_eval
import verify
import vlm_cuboid as vc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    res = json.load(open(a.results))
    s = res["summary"]
    K, W, H = s["intrinsics"], s["width"], s["height"]
    imgs = attr_eval.frames_of(res, a.video)
    vlm = vc.VLM()
    out = copy.deepcopy(res)
    for fr in out["frames"]:
        cubs = [vc.Cuboid.from_dict(d) for d in fr["cuboids_preverify"]]
        kept, allv = verify.verify(vlm, imgs[fr["frame"]], cubs, K, W, H, s["query"], a.thr)
        fr["cuboids_preverify"] = [c.to_dict() for c in allv]
        fr["cuboids"] = [c.to_dict() for c in kept]
    out["summary"]["verify"] = {"thr": a.thr, "reverified": True,
                                "n_before": sum(len(f["cuboids_preverify"]) for f in out["frames"]),
                                "n_after": sum(len(f["cuboids"]) for f in out["frames"])}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "results.json", "w"), indent=1, ensure_ascii=False)
    print(out["summary"]["verify"])


if __name__ == "__main__":
    main()
