"""VLM(Qwen3-VL) 기반 영상 자연어 질의 → 3D cuboid 생성 파이프라인.

사용 예:
  python vlm_cuboid.py --video data/person-bicycle-car-detection.mp4 \
      --query "all cars and people" --fps 1 --max-frames 20 --out outputs/intel_pbc

  # 이미지 시퀀스 폴더 + 알려진 내부 파라미터
  python vlm_cuboid.py --video data/kitti/.../image_02/data --seq-fps 10 --fps 1 \
      --intrinsics 721.5 721.5 609.6 172.9 --query "cars and pedestrians" --out outputs/kitti_0005
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import anchor  # noqa: E402  (anchor 는 vlm_cuboid 를 지연 참조)
import verify as verify_mod  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

PROMPT_TMPL = (
    "Find {query} in this image. For each object, provide its 3D bounding box. "
    "The output format required is JSON: "
    '`[{{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],"label":"category"}}]`. '
    "If there is no matching object, output `[]`."
)

PROMPT_2D = (
    'Locate {query} in this image. Output JSON: [{{"bbox_2d":[x1,y1,x2,y2],"label":"category"}}]. '
    "If there is no matching object, output []."
)

PROMPT_GUIDED = (
    'Locate the {label} inside the region [{box}] (normalized 0-1000) and provide its 3D bounding box. '
    "Output exactly one object. The output format required is JSON: "
    '`[{{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],"label":"category"}}]`.'
)

PROMPT_TMPL_K = (
    "The camera intrinsics are fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f} (image size {w}x{h}). "
    + PROMPT_TMPL
)


# --------------------------------------------------------------------------------------
# Frame loading
# --------------------------------------------------------------------------------------
@dataclass
class Frame:
    index: int          # 원본 영상 내 프레임 번호
    time_s: float
    image: np.ndarray   # BGR


def load_frames(src: str, fps: float, max_frames: int | None, seq_fps: float = 10.0,
                start_s: float = 0.0) -> tuple[list[Frame], float]:
    p = Path(src)
    frames: list[Frame] = []
    if p.is_dir():
        files = sorted([f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")])
        src_fps = seq_fps
        step = max(1, round(src_fps / fps))
        for i in range(int(start_s * src_fps), len(files), step):
            frames.append(Frame(i, i / src_fps, cv2.imread(str(files[i]))))
            if max_frames and len(frames) >= max_frames:
                break
        return frames, src_fps
    cap = cv2.VideoCapture(str(p))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i >= start_s * src_fps and (i - int(start_s * src_fps)) % step == 0:
            frames.append(Frame(i, i / src_fps, img))
            if max_frames and len(frames) >= max_frames:
                break
        i += 1
    cap.release()
    return frames, src_fps


def default_intrinsics(w: int, h: int, fov_deg: float = 60.0) -> dict:
    """내부 파라미터가 없을 때 수평 FOV 가정. (cookbook 은 fy 를 h 로 계산해 fx!=fy 가 되지만,
    정사각 픽셀이 물리적으로 맞으므로 fx=fy 사용)"""
    f = w / (2 * math.tan(math.radians(fov_deg) / 2))
    return {"fx": f, "fy": f, "cx": w / 2, "cy": h / 2}


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
def parse_json_list(text: str) -> tuple[list, bool]:
    """VLM 출력에서 JSON 리스트 추출. (결과, 파싱성공여부)"""
    m = re.search(r"```json(.*?)(```|$)", text, re.S)
    s = m.group(1) if m else text
    i, j = s.find("["), s.rfind("]")
    data = None
    if i != -1 and j != -1:
        try:
            data = json.loads(s[i:j + 1])
        except json.JSONDecodeError:
            data = None
    if data is None:
        # 잘린 출력 복구: 완결된 {...} 객체만 개별 파싱 (닫는 ']' 가 없으면 bbox 배열의 ']' 를 오인하므로 정규식 사용)
        data = []
        for e in re.findall(r"\{[^{}]*\}", s):
            try:
                data.append(json.loads(e))
            except json.JSONDecodeError:
                pass
        if not data:
            return [], False
    if isinstance(data, dict):
        data = [data]
    return data, True


@dataclass
class Cuboid:
    label: str
    center: list[float]      # camera coords (x right, y down, z forward), m
    size: list[float]        # x_size, y_size, z_size (m)
    angles: list[float]      # raw 3 angle values (output order)
    raw: list = field(default_factory=list)
    track_id: int = -1
    source: str = "3d"       # 3d | 3d+2d (2D 앵커 보정됨) | 2d (2D 로만 찾아 사전크기로 생성)
    query: str = ""          # 이 cuboid 를 만든 하위 질의
    box2d: list | None = None  # 매칭된 2D 박스 (px)
    p_yes: float | None = None  # 속성 검증 점수


    def to_dict(self):
        return {"label": self.label, "center": self.center, "size": self.size,
                "angles": self.angles, "track_id": self.track_id, "raw": self.raw, "source": self.source,
                "query": self.query, "box2d": self.box2d, "p_yes": self.p_yes}

    @staticmethod
    def from_dict(d: dict) -> "Cuboid":
        return Cuboid(d["label"], d["center"], d["size"], d["angles"], raw=d.get("raw", []),
                      track_id=d.get("track_id", -1), source=d.get("source", "3d"),
                      query=d.get("query", ""), box2d=d.get("box2d"), p_yes=d.get("p_yes"))


def class_of(label: str) -> str:
    """자유형식 VLM 라벨 → vehicle / person / cyclist / other."""
    l = label.lower()
    if any(k in l for k in ("cyclist", "bicycl", "bike", "rider", "자전거")):
        return "cyclist"
    if any(k in l for k in ("person", "pedestrian", "people", "man", "woman", "child", "human", "사람", "보행")):
        return "person"
    if any(k in l for k in ("car", "van", "truck", "bus", "vehicle", "suv", "taxi", "차")):
        return "vehicle"
    return "other"


def dedup(cubs: list[Cuboid], tol: float = 0.3) -> tuple[list[Cuboid], int]:
    """VLM 이 동일 객체를 반복 출력하는 경우 제거 (같은 라벨, 중심 거리 < tol m)."""
    keep: list[Cuboid] = []
    for c in cubs:
        if any(k.label == c.label and np.linalg.norm(np.subtract(k.center, c.center)) < tol for k in keep):
            continue
        keep.append(c)
    return keep, len(cubs) - len(keep)


def to_cuboids(items: list) -> list[Cuboid]:
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        b = it.get("bbox_3d")
        if not isinstance(b, list) or len(b) < 6:
            continue
        try:
            b = [float(v) for v in b]
        except (TypeError, ValueError):
            continue
        ang = (b[6:9] + [0.0, 0.0, 0.0])[:3]
        out.append(Cuboid(str(it.get("label", "object")), b[0:3], b[3:6], ang, raw=b))
    return out


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
# 각도 해석 규약. 공식 문서는 [roll, pitch, yaw](rad), cookbook 시각화 코드는 [pitch, yaw, roll](deg)로
# 서로 다르다. KITTI GT 검증 결과 실제 출력은 [pitch, yaw, roll] × π rad 이다 (TEST_REPORT.md 참고).
ANGLE_CONV = {"order": "pyr", "unit": "pi"}


def angles_pyr(c: "Cuboid", order: str | None = None, unit: str | None = None) -> tuple[float, float, float]:
    order = order or ANGLE_CONV["order"]
    unit = unit or ANGLE_CONV["unit"]
    scale = {"deg": math.pi / 180, "rad": 1.0, "pi": math.pi}[unit]
    a = [v * scale for v in c.angles]
    d = dict(zip(order, a))  # e.g. order="pyr" → a[0]=pitch, a[1]=yaw, a[2]=roll
    return d["p"], d["y"], d["r"]


def cuboid_corners(c: Cuboid, order: str | None = None, unit: str | None = None) -> np.ndarray:
    """8x3 corners. 회전 적용 순서는 cookbook `convert_3dbbox` 와 동일 (Rx(pitch) → Ry(yaw) → Rz(roll))."""
    x, y, z = c.center
    hx, hy, hz = (s / 2 for s in c.size)
    pitch, yaw, roll = angles_pyr(c, order, unit)
    local = np.array([[sx * hx, sy * hy, sz * hz]
                      for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], dtype=float)
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    return local @ R.T + np.array([x, y, z])


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def project(pts: np.ndarray, K: dict) -> np.ndarray:
    z = np.clip(pts[:, 2], 1e-3, None)
    return np.stack([K["fx"] * pts[:, 0] / z + K["cx"], K["fy"] * pts[:, 1] / z + K["cy"]], 1)


COLORS = {"car": (0, 200, 255), "vehicle": (0, 200, 255), "truck": (0, 140, 255), "van": (0, 160, 255),
          "bus": (0, 100, 255), "person": (80, 255, 80), "pedestrian": (80, 255, 80),
          "cyclist": (255, 120, 255), "bicycle": (255, 120, 255)}


def color_for(label: str):
    l = label.lower()
    for k, v in COLORS.items():
        if k in l:
            return v
    return (255, 255, 0)


def draw_cuboids(img: np.ndarray, cubs: list[Cuboid], K: dict, gt: list[np.ndarray] | None = None,
                 boxes2d: list | None = None) -> np.ndarray:
    out = img.copy()
    for b in boxes2d or []:  # VLM 2D 앵커 (흰 점선 느낌의 얇은 사각형)
        x0, y0, x1, y1 = (int(v) for v in b)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_4)
    if gt:
        for corners in gt:
            if (corners[:, 2] <= 0.1).any():
                continue
            uv = project(corners, K).astype(int)
            for a, b in EDGES:
                cv2.line(out, tuple(uv[a]), tuple(uv[b]), (200, 200, 200), 1, cv2.LINE_AA)
    for c in cubs:
        corners = cuboid_corners(c)
        if (corners[:, 2] <= 0.1).any():
            continue
        uv = project(corners, K).astype(int)
        col = color_for(c.label)
        for a, b in EDGES:
            cv2.line(out, tuple(uv[a]), tuple(uv[b]), col, 2, cv2.LINE_AA)
        # 앞면(+x 방향 = heading 가정) 강조: corners 0..3 은 local x=+hx
        cv2.line(out, tuple(uv[0]), tuple(uv[3]), col, 1, cv2.LINE_AA)
        cv2.line(out, tuple(uv[1]), tuple(uv[2]), col, 1, cv2.LINE_AA)
        top = uv[:, 1].argmin()
        mark = {"3d+2d": "", "3d": "?", "2d": "*", "2d->3d": "+"}.get(c.source, "")
        tag = f"{c.label}{mark}{'#'+str(c.track_id) if c.track_id >= 0 else ''} {c.center[2]:.1f}m"
        if c.p_yes is not None:
            tag += f" p={c.p_yes:.2f}"
        cv2.putText(out, tag, (int(uv[top, 0]), max(12, int(uv[top, 1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------------------
# Simple 3D tracker (temporal consistency, track id)
# --------------------------------------------------------------------------------------
class Tracker:
    def __init__(self, max_dist: float = 4.0):
        self.max_dist = max_dist
        self.tracks: dict[int, np.ndarray] = {}
        self.labels: dict[int, str] = {}
        self.next_id = 0

    def update(self, cubs: list[Cuboid]):
        from scipy.optimize import linear_sum_assignment
        ids = list(self.tracks)
        if ids and cubs:
            D = np.array([[np.linalg.norm(np.array(c.center) - self.tracks[t]) for t in ids] for c in cubs])
            r, k = linear_sum_assignment(D)
            for ri, ki in zip(r, k):
                if D[ri, ki] < self.max_dist:
                    cubs[ri].track_id = ids[ki]
        for c in cubs:
            if c.track_id < 0:
                c.track_id = self.next_id
                self.next_id += 1
            self.tracks[c.track_id] = np.array(c.center)
            self.labels[c.track_id] = c.label


# --------------------------------------------------------------------------------------
# VLM
# --------------------------------------------------------------------------------------
class RepeatStop:
    """생성 중 동일한 bbox 항목이 `max_repeat` 회 이상 나오면 중단 (반복 루프 조기 종료).
    max_objects>0 이면 완결된 bbox 항목이 그 개수에 도달하는 즉시 중단 (guided 질의: 첫 객체만 사용)."""

    def __init__(self, tokenizer, prompt_len: int, max_repeat: int = 3, every: int = 16, max_objects: int = 0):
        self.tok, self.prompt_len, self.max_repeat, self.every = tokenizer, prompt_len, max_repeat, every
        self.max_objects = max_objects
        self.triggered = False

    def __call__(self, input_ids, scores, **kw):
        n = input_ids.shape[1] - self.prompt_len
        if n == 0 or n % self.every:
            return False
        txt = self.tok.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        ents = re.findall(r'\{[^{}]*"bbox_[23]d"[^{}]*\}', txt)
        if ents and max(ents.count(e) for e in set(ents)) >= self.max_repeat:
            self.triggered = True
            return True
        return bool(self.max_objects and len(ents) >= self.max_objects)


class RepeatStopBatch(RepeatStop):
    """RepeatStop 의 배치 버전: 행별로 종료 여부(bool 텐서)를 반환."""

    def __init__(self, tokenizer, prompt_len: int, n: int, max_repeat: int = 3, every: int = 16,
                 max_objects: int = 0, use_repeat: bool = True):
        super().__init__(tokenizer, prompt_len, max_repeat, every, max_objects)
        self.done, self.rep = [False] * n, [False] * n
        self.use_repeat = use_repeat

    def __call__(self, input_ids, scores, **kw):
        import torch
        n = input_ids.shape[1] - self.prompt_len
        if n and n % self.every == 0:
            for b in range(input_ids.shape[0]):
                if self.done[b]:
                    continue
                txt = self.tok.decode(input_ids[b, self.prompt_len:], skip_special_tokens=True)
                ents = re.findall(r'\{[^{}]*"bbox_[23]d"[^{}]*\}', txt)
                if self.use_repeat and ents and max(ents.count(e) for e in set(ents)) >= self.max_repeat:
                    self.done[b] = self.rep[b] = True
                elif self.max_objects and len(ents) >= self.max_objects:
                    self.done[b] = True
        return torch.tensor(self.done, dtype=torch.bool, device=input_ids.device)


class VLM:
    def __init__(self, model_id: str = MODEL_ID, max_pixels: int = 1280 * 28 * 28, no_repeat_ngram: int = 0,
                 repeat_stop: bool = False):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"  # 배치 생성용 (단일 샘플에는 영향 없음)
        self.max_pixels = max_pixels
        # greedy 디코딩 시 동일 박스를 max_new_tokens 까지 반복하는 루프 완화용
        self.gen_kw = {"no_repeat_ngram_size": no_repeat_ngram} if no_repeat_ngram > 0 else {}
        self.repeat_stop = repeat_stop
        self.last_repeat_stopped = False

    def chat(self, content: list, max_new_tokens: int = 1024, max_objects: int = 0) -> str:
        msgs = [{"role": "user", "content": content}]
        inputs = self._prep(msgs).to(self.model.device)
        kw = dict(self.gen_kw)
        rs = None
        if self.repeat_stop or max_objects:
            from transformers import StoppingCriteriaList
            rs = RepeatStop(self.processor.tokenizer, inputs["input_ids"].shape[1],
                            every=8 if max_objects else 16, max_objects=max_objects)
            kw["stopping_criteria"] = StoppingCriteriaList([rs])
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **kw)
        self.last_repeat_stopped = bool(rs and rs.triggered)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def chat_batch(self, contents: list, max_new_tokens: int = 1024, max_objects: int = 0,
                   batch_size: int = 8) -> list[str]:
        """같은 이미지에 대한 여러 질의를 한 번에 생성 (디코딩은 메모리 대역폭 병목 → 배치로 거의 공짜).
        행별 RepeatStop/max_objects 종료 지원. returns 출력 텍스트 리스트 (입력 순서)."""
        from transformers import StoppingCriteriaList
        outs, self.last_repeat_stopped = [], 0
        for k in range(0, len(contents), batch_size):
            chunk = contents[k:k + batch_size]
            inputs = self._prep([[{"role": "user", "content": c}] for c in chunk]).to(self.model.device)
            L = inputs["input_ids"].shape[1]
            rs = RepeatStopBatch(self.processor.tokenizer, L, len(chunk), every=8 if max_objects else 16,
                                 max_objects=max_objects, use_repeat=self.repeat_stop)
            kw = dict(self.gen_kw, stopping_criteria=StoppingCriteriaList([rs]))
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **kw)
            self.last_repeat_stopped += sum(rs.rep)
            outs += self.processor.batch_decode(out[:, L:], skip_special_tokens=True)
        return outs

    def c3d(self, img_bgr, query, K=None):
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        h, w = img_bgr.shape[:2]
        prompt = (PROMPT_TMPL_K.format(query=query, w=w, h=h, **K) if K else PROMPT_TMPL.format(query=query))
        return [{"type": "image", "image": pil, "max_pixels": self.max_pixels}, {"type": "text", "text": prompt}]

    def c2d(self, img_bgr, query):
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        return [{"type": "image", "image": pil, "max_pixels": self.max_pixels},
                {"type": "text", "text": PROMPT_2D.format(query=query)}]

    def cguided(self, img_bgr, b):
        h, w = img_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        box = ", ".join(str(int(x)) for x in (b.xyxy[0] / w * 1000, b.xyxy[1] / h * 1000,
                                                b.xyxy[2] / w * 1000, b.xyxy[3] / h * 1000))
        return [{"type": "image", "image": pil, "max_pixels": self.max_pixels},
                {"type": "text", "text": PROMPT_GUIDED.format(label=b.label, box=box)}]

    def _prep(self, msgs):
        from qwen_vl_utils import process_vision_info
        batched = isinstance(msgs[0], list)
        text = ([self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
                if batched else self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        images, videos, vkw = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True,
                                                  return_video_metadata=True)
        video_metadata = None
        if videos is not None:
            videos, video_metadata = zip(*videos)
            videos, video_metadata = list(videos), list(video_metadata)
        return self.processor(text=text, images=images, videos=videos, video_metadata=video_metadata,
                              do_resize=False, return_tensors="pt", padding=batched, **vkw)

    def ground3d(self, img_bgr: np.ndarray, query: str, K: dict | None = None) -> tuple[str, float]:
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        h, w = img_bgr.shape[:2]
        prompt = (PROMPT_TMPL_K.format(query=query, w=w, h=h, **K) if K else PROMPT_TMPL.format(query=query))
        t0 = time.time()
        txt = self.chat([{"type": "image", "image": pil, "max_pixels": self.max_pixels},
                         {"type": "text", "text": prompt}])
        return txt, time.time() - t0

    def ground2d(self, img_bgr: np.ndarray, query: str) -> tuple[str, float]:
        """2D grounding. bbox_2d 는 0~1000 상대좌표로 출력됨."""
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        t0 = time.time()
        txt = self.chat([{"type": "image", "image": pil, "max_pixels": self.max_pixels},
                         {"type": "text", "text": PROMPT_2D.format(query=query)}])
        return txt, time.time() - t0

    def guided3d(self, img_bgr: np.ndarray, boxes: list, first_only: bool = True,
                 batch_size: int = 1) -> tuple[list, str]:
        """2D 박스를 하나씩 지정해 3D 박스를 재질의 (전체 이미지 기준 → 카메라 기하 유지).
        여러 박스를 한 번에 지정하면 모델이 박스를 무시하고 같은 출력을 반복함(§5.5) → 박스별 단일 질의.
        반환: 박스별 후보 Cuboid 리스트 (출력 여러 개면 모두 반환, 선택은 anchor.apply 에서)."""
        if batch_size > 1:
            texts = self.chat_batch([self.cguided(img_bgr, b) for b in boxes], max_new_tokens=200,
                                    max_objects=1 if first_only else 0, batch_size=batch_size)
            return [to_cuboids(parse_json_list(t)[0]) for t in texts], "\n---\n".join(texts)
        h, w = img_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        out, texts = [], []
        for b in boxes:
            box = ", ".join(str(int(x)) for x in (b.xyxy[0] / w * 1000, b.xyxy[1] / h * 1000,
                                                    b.xyxy[2] / w * 1000, b.xyxy[3] / h * 1000))
            txt = self.chat([{"type": "image", "image": pil, "max_pixels": self.max_pixels},
                             {"type": "text", "text": PROMPT_GUIDED.format(label=b.label, box=box)}],
                            max_new_tokens=200, max_objects=1 if first_only else 0)
            texts.append(txt)
            out.append(to_cuboids(parse_json_list(txt)[0]))
        return out, "\n---\n".join(texts)

    def yes_prob(self, pil_img, question: str) -> float:
        """첫 생성 토큰 분포에서 P(yes)/(P(yes)+P(no))."""
        if not hasattr(self, "_yn_ids"):
            tok = self.processor.tokenizer
            ids = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws})
            self._yn_ids = (ids(["yes", "Yes", " yes", " Yes", "YES"]), ids(["no", "No", " no", " No", "NO"]))
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil_img, "max_pixels": 512 * 512},
                                              {"type": "text", "text": question}]}]
        inputs = self._prep(msgs).to(self.model.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        p = self.torch.softmax(logits, -1)
        py, pn = p[self._yn_ids[0]].sum().item(), p[self._yn_ids[1]].sum().item()
        return py / (py + pn + 1e-12)

    def video_query(self, video_path: str, question: str, fps: float = 1.0, max_pixels: int = 360 * 640) -> str:
        return self.chat([{"type": "video", "video": video_path, "fps": fps, "max_pixels": max_pixels},
                          {"type": "text", "text": question}], max_new_tokens=512)


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------
def select_guided(boxes: list, min_size: float = 0.0, max_n: int = 0) -> list[int]:
    """guided 재질의할 2D 박스 인덱스: sqrt(면적) >= min_size, 큰 박스 우선으로 최대 max_n 개."""
    sz = [math.sqrt(max(0.0, (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1]))) for b in boxes]
    idx = sorted((i for i, v in enumerate(sz) if v >= min_size), key=lambda i: -sz[i])
    return sorted(idx[:max_n] if max_n > 0 else idx)


def run(args):
    ANGLE_CONV.update(order=args.angle_order, unit=args.angle_unit)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    frames, src_fps = load_frames(args.video, args.fps, args.max_frames, args.seq_fps, args.start)
    h, w = frames[0].image.shape[:2]
    K = (dict(zip(["fx", "fy", "cx", "cy"], args.intrinsics)) if args.intrinsics
         else default_intrinsics(w, h, args.fov))
    print(f"[info] {len(frames)} frames ({w}x{h}), src_fps={src_fps:.2f}, K={K}")

    vlm = VLM(args.model, args.max_pixels, args.no_repeat_ngram, args.repeat_stop)
    torch = vlm.torch
    torch.cuda.reset_peak_memory_stats()

    video_answer = None
    if args.video_question and Path(args.video).is_file():
        t0 = time.time()
        video_answer = vlm.video_query(args.video, args.video_question)
        print(f"[video-level] ({time.time()-t0:.1f}s) {video_answer}")

    tracker = Tracker(args.track_dist)
    records = []
    writer = None
    queries = [q.strip() for q in args.query.split("|") if q.strip()]
    n_repeat_stops = 0
    for f in frames:
        txts, dt, ok, allc, boxes, txts2d = [], 0.0, True, [], [], []
        st = {"t_ground": 0.0, "t_3d": 0.0, "t_2d": 0.0, "t_guided": 0.0, "t_verify": 0.0, "n_guided_calls": 0, "n_guided_skipped": 0}
        if args.batch > 1:  # 3D·2D 하위 질의 전부를 한 배치로 생성
            Kp = K if args.intrinsics_in_prompt else None
            cs = [vlm.c3d(f.image, q, Kp) for q in queries] + ([vlm.c2d(f.image, q) for q in queries]
                                                                if args.anchor2d else [])
            t0 = time.time()
            bt = vlm.chat_batch(cs, batch_size=args.batch)
            st["t_ground"] = time.time() - t0
            n_repeat_stops += vlm.last_repeat_stopped
            pre = {("3d", q): (bt[i], 0.0) for i, q in enumerate(queries)}
            pre.update({("2d", q): (bt[len(queries) + i], 0.0) for i, q in enumerate(queries)} if args.anchor2d else {})
            dt += st["t_ground"]
        else:
            pre = None
        for q in queries:  # '|' 로 나눈 하위 질의를 각각 실행 후 병합 (클래스별 분해)
            if pre:
                t, d = pre[("3d", q)]
            else:
                t, d = vlm.ground3d(f.image, q, K if args.intrinsics_in_prompt else None)
                n_repeat_stops += vlm.last_repeat_stopped
            it, o = parse_json_list(t)
            txts.append(t)
            dt += d
            st["t_3d"] += d
            ok &= o
            new = to_cuboids(it)
            for c in new:
                c.query = q
            allc += new
            if args.anchor2d:
                if pre:
                    t2, d2 = pre[("2d", q)]
                else:
                    t2, d2 = vlm.ground2d(f.image, q)
                    n_repeat_stops += vlm.last_repeat_stopped
                it2, o2 = parse_json_list(t2)
                txts2d.append(t2)
                dt += d2
                st["t_2d"] += d2
                ok &= o2
                for b in anchor.parse_boxes2d(it2, w, h):
                    b.query = q
                    boxes.append(b)
        if not pre:
            st["t_ground"] = st["t_3d"] + st["t_2d"]
        txt = "\n---\n".join(txts)
        cubs, n_dup = dedup(allc)
        n_box_all = len(boxes)
        boxes = anchor.nms(boxes, args.nms_2d)
        n_dup += n_box_all - len(boxes)
        raw_cubs = [c.to_dict() for c in cubs]
        astats = None
        if args.anchor2d:
            guided_txt = []

            def guided_fn(bs, _img=f.image):
                sel = select_guided(bs, args.guided_min_size, args.guided_max)
                st["n_guided_calls"] += len(sel)
                st["n_guided_skipped"] += len(bs) - len(sel)
                if not sel:
                    return [[] for _ in bs]
                t0 = time.time()
                r, t = vlm.guided3d(_img, [bs[i] for i in sel], first_only=args.guided_first_only,
                                    batch_size=args.batch)
                guided_txt.append(t)
                guided_time.append(time.time() - t0)
                out_ = [[] for _ in bs]
                for i, c in zip(sel, r):
                    out_[i] = c
                return out_

            guided_time = []
            cubs, astats = anchor.apply(cubs, boxes, K, w, h, args.w_depth, args.require_2d, args.fill_missing,
                                        guided_fn if args.guided3d else None)
            dt += sum(guided_time)
            st["t_guided"] = sum(guided_time)
        pre_verify = None
        if args.verify:
            t0 = time.time()
            cubs, allv = verify_mod.verify(vlm, f.image, cubs, K, w, h, args.query, args.verify_thr)
            st["t_verify"] = time.time() - t0
            dt += st["t_verify"]
            pre_verify = [c.to_dict() for c in allv]
        tracker.update(cubs)
        vis = draw_cuboids(f.image, cubs, K, boxes2d=[b.xyxy for b in boxes] if args.anchor2d else None)
        cv2.putText(vis, f"t={f.time_s:.1f}s  q='{args.query}'  n={len(cubs)}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / "frames" / f"{f.index:06d}.jpg"), vis)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(1.0, args.fps), (w, h))
        writer.write(vis)
        records.append({"frame": f.index, "time_s": f.time_s, "latency_s": dt, "parse_ok": ok,
                        "n_duplicates_removed": n_dup, "raw_text": txt, "cuboids": [c.to_dict() for c in cubs],
                        "stage": st})
        if pre_verify is not None:
            records[-1]["cuboids_preverify"] = pre_verify
        if args.anchor2d:
            if args.guided3d:
                records[-1]["raw_text_guided"] = "\n---\n".join(guided_txt)
            records[-1].update(cuboids_raw=raw_cubs, raw_text_2d="\n---\n".join(txts2d), anchor_stats=astats,
                               boxes2d=[{"label": b.label, "xyxy": b.xyxy.tolist()} for b in boxes])
        print(f"[{f.index:5d}] {dt:5.2f}s ok={ok} n={len(cubs)} "
              + ", ".join(f"{c.label}#{c.track_id}@{c.center[2]:.1f}m" for c in cubs))
    if writer:
        writer.release()

    lat = [r["latency_s"] for r in records]
    summary = {
        "video": args.video, "query": args.query, "model": args.model, "intrinsics": K, "width": w, "height": h,
        "intrinsics_in_prompt": args.intrinsics_in_prompt, "no_repeat_ngram": args.no_repeat_ngram,
        "repeat_stop": args.repeat_stop, "n_repeat_stops": int(n_repeat_stops),
        "angle_conv": dict(ANGLE_CONV),
        "verify": args.verify and {"thr": args.verify_thr,
                                   "n_before": sum(len(r.get("cuboids_preverify", r["cuboids"])) for r in records),
                                   "n_after": sum(len(r["cuboids"]) for r in records)},
        "anchor2d": args.anchor2d and {"w_depth": args.w_depth, "require_2d": args.require_2d,
                                       "fill_missing": args.fill_missing,
                                       **{k: int(sum(r["anchor_stats"][k] for r in records))
                                          for k in ("matched", "dropped_3d_only", "filled_from_2d", "guided_3d",
                                                    "guided_3d_rejected", "n_2d", "n_3d")},
                                       "guided3d": args.guided3d and {
                                           "min_size": args.guided_min_size, "max": args.guided_max,
                                           "first_only": args.guided_first_only,
                                           "calls": int(sum(r["stage"]["n_guided_calls"] for r in records)),
                                           "skipped": int(sum(r["stage"]["n_guided_skipped"] for r in records))}},
        "stage_mean_s": {k: float(np.mean([r["stage"][k] for r in records]))
                         for k in ("t_ground", "t_3d", "t_2d", "t_guided", "t_verify")},
        "batch": args.batch,
        "n_duplicates_removed": sum(r["n_duplicates_removed"] for r in records), "n_frames": len(records),
        "parse_success_rate": float(np.mean([r["parse_ok"] for r in records])),
        "latency_mean_s": float(np.mean(lat)), "latency_p90_s": float(np.percentile(lat, 90)),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "n_cuboids_total": sum(len(r["cuboids"]) for r in records),
        "n_tracks": tracker.next_id, "video_level_answer": video_answer,
    }
    json.dump({"summary": summary, "frames": records}, open(out / "results.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="mp4 경로 또는 이미지 시퀀스 폴더")
    ap.add_argument("--query", default="all vehicles and people",
                    help="자연어 질의. '|' 로 구분하면 하위 질의별로 실행 후 병합 (예: 'all cars and vans|all pedestrians and cyclists')")
    ap.add_argument("--video-question", default=None, help="(선택) 영상 전체에 대한 자연어 질의")
    ap.add_argument("--fps", type=float, default=1.0, help="샘플링 fps")
    ap.add_argument("--seq-fps", type=float, default=10.0, help="이미지 폴더 입력 시 원본 fps")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    ap.add_argument("--intrinsics-in-prompt", action="store_true")
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    ap.add_argument("--track-dist", type=float, default=4.0)
    ap.add_argument("--angle-order", default="pyr", help="출력 각도 3개의 의미 순서 (pyr | rpy)")
    ap.add_argument("--angle-unit", default="pi", choices=["rad", "deg", "pi"],
                    help="pi: 값 × π rad (KITTI GT 검증 결과 이 해석이 맞음)")
    ap.add_argument("--no-repeat-ngram", type=int, default=0, help=">0 이면 n-gram 반복 금지 (반복 루프 완화)")
    ap.add_argument("--repeat-stop", action="store_true", help="동일 항목 3회 반복 시 생성 조기 종료")
    ap.add_argument("--anchor2d", action="store_true", help="VLM 2D grounding 으로 cuboid 위치 보정")
    ap.add_argument("--w-depth", type=float, default=3.0,
                    help="2D 보정 시 VLM 깊이 유지 가중치 (inf = 깊이 고정, 0 = 2D 박스만으로 깊이 결정)")
    ap.add_argument("--require-2d", action="store_true", help="2D 근거 없는 3D cuboid 제거 (환각 억제)")
    ap.add_argument("--fill-missing", action="store_true", help="2D 로만 찾은 객체를 사전크기 cuboid 로 보충")
    ap.add_argument("--nms-2d", type=float, default=0.6, help="하위 질의 간 2D 박스 중복 제거 IoU 임계값")
    ap.add_argument("--guided3d", action="store_true",
                    help="3D 가 없는 2D 박스에 대해 박스를 지정해 3D 재질의 (재현율 개선)")
    ap.add_argument("--guided-min-size", type=float, default=0.0,
                    help="guided 재질의 대상 2D 박스 최소 크기 sqrt(w*h) px (작은 원거리 박스는 거의 실패, §5.6)")
    ap.add_argument("--guided-max", type=int, default=0, help="프레임당 guided 재질의 상한 (큰 박스 우선, 0=무제한)")
    ap.add_argument("--guided-all-objects", dest="guided_first_only", action="store_false",
                    help="guided 출력에서 첫 객체 이후도 생성 (기본: 첫 객체에서 생성 중단)")
    ap.add_argument("--batch", type=int, default=1,
                    help=">1 이면 같은 프레임의 3D·2D 하위 질의와 guided 질의를 배치 생성 (지연 단축, §5.6)")
    ap.add_argument("--verify", action="store_true", help="각 cuboid crop 에 yes/no 재질의로 속성 검증")
    ap.add_argument("--verify-thr", type=float, default=0.5, help="P(yes) 임계값")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    # anchor.py 가 `vlm_cuboid` 모듈을 참조하므로, __main__ 이중 로딩을 피하려고 모듈 경유로 실행
    import vlm_cuboid
    vlm_cuboid.main()
