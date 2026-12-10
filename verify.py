"""속성 검증: 최종 cuboid 영역을 잘라 VLM 에 yes/no 로 재질의 → P(yes) 로 필터.

- crop 영역: 매칭된 2D 박스(있으면) 또는 cuboid 투영 사각형, 여백 margin 비율 추가.
- 질문: 해당 cuboid 를 만든 하위 질의 문구를 그대로 사용.
- 점수: 첫 생성 토큰의 softmax 에서 P(yes) / (P(yes)+P(no)).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

import anchor
import vlm_cuboid as vc

VERIFY_PROMPT = ('Look at the main object in the center of this image crop. '
                 'Does it match the description "{query}"? Answer with only "yes" or "no".')
# "all cars and people" 같은 복수형 클래스 질의를 그대로 넣으면 단일 객체에 no 로 답함 (§5.4) → 범주 질문으로 변환
VERIFY_PROMPT_CLASS = ('Look at the main object in the center of this image crop. '
                       'Is it one of the following: {query}? Answer with only "yes" or "no".')


def verify_prompt(q: str) -> str:
    ql = q.strip()
    if ql.lower().startswith("all "):
        return VERIFY_PROMPT_CLASS.format(query=ql[4:])
    return VERIFY_PROMPT.format(query=ql)


def crop_box(c, K, W, H):
    if getattr(c, "box2d", None) is not None:
        return np.array(c.box2d, dtype=float)
    r = anchor.proj_rect(vc.cuboid_corners(c), K)
    return None if r is None else anchor.clip(r, W, H)


def crop(img, xyxy, margin=0.15, min_side=4):
    x0, y0, x1, y1 = xyxy
    H, W = img.shape[:2]
    mw, mh = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = int(max(0, x0 - mw)), int(max(0, y0 - mh))
    x1, y1 = int(min(W, x1 + mw)), int(min(H, y1 + mh))
    if x1 - x0 < min_side or y1 - y0 < min_side:
        return None
    return img[y0:y1, x0:x1]


def verify(vlm, img_bgr, cubs, K, W, H, default_query: str, thr: float = 0.5):
    """각 cuboid 에 p_yes 부여. returns (kept, all)."""
    kept = []
    for c in cubs:
        xy = crop_box(c, K, W, H)
        patch = None if xy is None else crop(img_bgr, xy)
        if patch is None:
            c.p_yes = 0.0
            continue
        q = getattr(c, "query", "") or default_query
        pil = Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
        c.p_yes = vlm.yes_prob(pil, verify_prompt(q))
        if c.p_yes >= thr:
            kept.append(c)
    return kept, cubs
