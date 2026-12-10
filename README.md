# VLM 기반 자연어 질의형 3D Cuboid 생성 테스트

영상과 자연어 질의(예: `"all cars, vans and trucks"`, `"the white car"`)를 입력하면, VLM([Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct))이 차량·사람을 찾아 **3D Cuboid**(카메라 좌표계, m 단위)를 생성합니다. 이 저장소는 그 결과를 KITTI 정답과 비교해 평가하고, 학습 없이 **추론 파이프라인 설계와 후처리**만으로 성능을 개선한 실습 코드입니다.

![KITTI 결과 예시 (색: 예측, 회색: 정답)](docs/images/kitti_result.jpg)

## 파이프라인

```
프레임 샘플링
  → 클래스별 하위 질의로 3D grounding (bbox_3d)  ┐ 반복 출력 조기 종료 (RepeatStop)
  → 같은 질의로 2D grounding (bbox_2d)           ┘
  → 2D 앵커 보정: 3D 투영이 2D 박스에 맞도록 위치 최적화, 2D 근거 없는 3D 제거
  → 박스 지정 3D 재질의: 2D만 있고 3D가 없는 객체를 다시 질의 (재현율 개선)
  → 속성 검증: 박스 영역 crop에 yes/no 재질의, P(yes)로 필터
  → 프레임 간 추적 → 오버레이 영상 / results.json
```

## 결과 요약 (KITTI raw 0005, 31프레임)

| 단계 | 재현율 | 정밀도* | 3D IoU | 깊이 오차 | 지연(평균) |
|---|---|---|---|---|---|
| 클래스별 질의 분해 + 반복 조기 종료 | 0.733 | 0.602 | 0.308 | 1.20 m | 11.3 s |
| + 2D 앵커 보정 | 0.733 | 0.700 | 0.327 | 1.07 m | 21.8 s |
| + 박스 지정 3D 재질의 | 0.848 | 0.706 | 0.323 | 1.12 m | 44.7 s |
| + 재질의 선별·조기 종료 (**최종 구성**) | **0.848** | **0.742** | 0.323 | 1.12 m | **25.4 s** |

\* KITTI tracklet에는 라벨이 없는 주차 차량 등이 있어 정밀도는 과소평가됩니다. 지연은 RTX 3090 기준입니다.

**속성 질의 검증**: 공개 영상의 속성 질의 7개 run에서 오답 후보 32건 중 30건을 제거하고 정답 66건 중 64건을 유지했습니다(`"white car"` 정밀도 0.50 → 1.00).

| 2D 앵커 보정 (위: 보정 전, 아래: 보정 후) | 박스 지정 3D 재질의 (위: 적용 전, 아래: 적용 후) |
|---|---|
| ![](docs/images/anchor_before_after.jpg) | ![](docs/images/guided_before_after.jpg) |

자세한 실험 과정과 수치는 [TEST_REPORT.md](TEST_REPORT.md)에 있습니다.

## 설치

RTX 3090(24GB)에서 테스트했습니다. 모델은 bf16 기준 VRAM 약 18GB를 사용합니다.

```bash
python -m venv .venv
# GPU 드라이버에 맞는 CUDA 빌드의 torch 를 먼저 설치 (예: 드라이버 535 → cu121)
.venv/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
```

다른 패키지를 설치하는 과정에서 torch가 최신 CUDA 빌드로 바뀌면 GPU를 인식하지 못할 수 있습니다. 이때는 위 명령으로 torch를 다시 설치합니다.

## 데이터셋

| 데이터셋 | 사용 데이터 | 특징 | 용도 |
|---|---|---|---|
| [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) | `2011_09_26_drive_0005_sync` 좌측 컬러 카메라(`image_02`), tracklet 정답, 카메라 보정값 | 독일 도심 주행 영상, 1242×375, 10 fps 154프레임 중 2 fps로 샘플링한 31프레임. 차량·보행자·자전거 3D 박스 정답 포함 | 3D 정량 평가 |
| [Intel IoT sample-videos](https://github.com/intel-iot-devkit/sample-videos) | `person-bicycle-car-detection.mp4`, `car-detection.mp4` | 높은 곳에서 내려다보는 CCTV 시점, 768×432, 1 fps 샘플링. 3D 정답 없음 | 부감 시점 정성 평가, 속성 질의("white car", "red car") 평가(수동 판정) |

```bash
./scripts/download_data.sh   # data/ 아래에 위 데이터를 내려받음
```

KITTI는 CC BY-NC-SA 3.0(비상업 용도)이라 저장소에 포함하지 않았습니다.

## 사용법

### 빠른 실행

```bash
./scripts/run_experiments.sh demo      # 권장 구성으로 KITTI 실행 + 평가 → outputs/demo_kitti/
./scripts/run_experiments.sh latency   # 리포트 §5 항목별 재현: query | anchor | verify | recall | latency | all
```

### 직접 실행

```bash
# 권장 설정 (주행 시점, 카메라 내부 파라미터 있음)
.venv/bin/python vlm_cuboid.py \
  --video data/kitti/2011_09_26/2011_09_26_drive_0005_sync/image_02/data --seq-fps 10 --fps 2 --max-frames 40 \
  --intrinsics 721.5377 721.5377 609.5593 172.854 \
  --query "all cars, vans and trucks|all pedestrians and cyclists" \
  --repeat-stop --anchor2d --w-depth 3 --require-2d --guided3d --guided-min-size 25 --nms-2d 0.6 --verify \
  --out outputs/kitti_run

# 평가 (KITTI tracklet 정답과 비교, frames_gt/ 에 정답 겹침 이미지 저장)
.venv/bin/python kitti_eval.py --drive data/kitti/2011_09_26/2011_09_26_drive_0005_sync \
  --calib data/kitti/2011_09_26 --results outputs/kitti_run/results.json --render

# 일반 영상 + 속성 질의 (내부 파라미터를 모르면 FOV 60° 가정)
.venv/bin/python vlm_cuboid.py --video data/person-bicycle-car-detection.mp4 --fps 1 --max-frames 60 \
  --query "the white car" --repeat-stop --anchor2d --require-2d --verify --out outputs/white_car
```

| 옵션 | 설명 |
|---|---|
| `--query "A\|B"` | `\|`로 하위 질의를 나눠 각각 실행한 뒤 병합합니다. 클래스별로 나누면 재현율이 오릅니다 |
| `--repeat-stop` | 같은 박스를 3번 반복 출력하면 생성을 중단합니다 |
| `--anchor2d --w-depth 3` | 2D grounding 박스로 3D 위치를 보정합니다. `w-depth`는 VLM 깊이를 유지하는 가중치입니다 |
| `--require-2d` | 2D 근거가 없는 3D 박스를 제거합니다(환각 억제) |
| `--guided3d` | 3D가 없는 2D 박스마다 박스를 지정해 3D를 다시 질의합니다 |
| `--guided-min-size 25` | 이보다 작은(sqrt(면적) px) 박스는 재질의를 생략합니다(지연 단축) |
| `--verify` | crop마다 yes/no로 재질의해 P(yes) < 0.5인 박스를 제거합니다 |
| `--fill-missing` | 2D로만 찾은 객체를 클래스 평균 크기 박스로 채웁니다(재현율↑, 깊이 정확도↓) |
| `--batch 8` | 같은 프레임의 질의를 배치로 생성합니다(지연 약 −37%, 출력이 비배치와 미세하게 다름) |

출력: `outputs/<run>/results.json`(프레임별 cuboid, 원시 출력, 단계별 시간), `overlay.mp4`, `frames/`.

## 주요 발견

- **3D 박스 각도 규약**: Qwen3-VL의 `bbox_3d` 마지막 3개 값은 `[pitch, yaw, roll] × π rad`입니다. 공식 문서(rad)와 cookbook 코드(deg)는 모두 KITTI 정답과 맞지 않았습니다.
- **반복 출력**: greedy 디코딩에서 같은 박스를 수십 번 출력하는 루프가 생깁니다. 질의를 클래스별로 나누고 반복을 감지해 중단하면 해결됩니다(`no_repeat_ngram`은 JSON 구조까지 막아 역효과).
- **깊이는 VLM, 위치는 2D**: 2D 박스 크기로 깊이를 다시 추정하면 오히려 나빠집니다. VLM 깊이를 유지하고 화면 위치만 2D에 맞추는 것이 최선이었습니다.
- **실행 간 변동**: 배치 처리 시 bf16 연산 순서 차이만으로 재현율이 ±0.05, 깊이 오차가 ±0.4 m 흔들렸습니다. 31프레임 평가에서 이보다 작은 차이는 유의하다고 보기 어렵습니다.

## 한계

- 단안 3D 검출 전용 모델(KITTI 3D IoU 0.5~0.7)보다 정확도가 낮습니다. "자연어로 대상을 지정해 대략적인 3D 위치와 크기를 얻는" 용도에 적합합니다.
- 위에서 내려다보는 CCTV 시점에서는 3D 깊이와 회전을 신뢰할 수 없습니다.
- 권장 설정에서도 프레임당 약 25초가 걸려 실시간 처리는 어렵습니다.

## 파일 구조

| 파일 | 내용 |
|---|---|
| `vlm_cuboid.py` | 메인 파이프라인 (VLM 호출, 파싱, 투영, 시각화, 추적, CLI) |
| `anchor.py` | 2D-3D 매칭, 위치 최적화, 재질의 결과 선택 |
| `verify.py` | 속성 검증 (crop + yes/no 확률) |
| `kitti_eval.py` | KITTI tracklet 정답 변환과 평가 지표 (2D/BEV/3D IoU, 깊이·방향 오차) |
| `attr_eval.py` | 속성 질의 평가 (후보 시트 생성, 수동 라벨 기반 정밀도·재현율) |
| `anchor_refine.py`, `reverify.py` | 저장된 결과에 보정·검증을 오프라인으로 다시 적용 |
| `scripts/download_data.sh` | 테스트 데이터 다운로드 |
| `scripts/run_experiments.sh` | 실험 실행 (`demo` = 권장 구성, `query`·`anchor`·`verify`·`recall`·`latency` = 리포트 §5 항목별 재현) |
| `TEST_REPORT.md` | 테스트 결과 리포트 |
