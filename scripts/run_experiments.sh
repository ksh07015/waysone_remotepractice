#!/usr/bin/env bash
# 실험 실행 스크립트 (TEST_REPORT.md §5 의 각 검증 항목 재현)
#
#   ./scripts/run_experiments.sh demo       # 권장 구성으로 KITTI 실행 + 평가 (가장 먼저 실행)
#   ./scripts/run_experiments.sh query      # §5.1–5.2 질의 방식·반복 출력 (K1–K6) + 부감 영상 기본 구성 (I1–I3)
#   ./scripts/run_experiments.sh anchor     # §5.3 2D 앵커 보정 (K7 + 변형 비교, I1a–I3a, I1b)
#   ./scripts/run_experiments.sh verify     # §5.4 속성 검증 (V1–V5, V1n, V2n)
#   ./scripts/run_experiments.sh recall     # §5.5 박스 지정 3D 재질의 (K8–K9, V3g, I1g)
#   ./scripts/run_experiments.sh latency    # §5.6 지연 최적화 (K10–K12)
#   ./scripts/run_experiments.sh all        # 전부 (RTX 3090 기준 수 시간)
#
# 결과: outputs/<run>/ (results.json, overlay.mp4, frames/, KITTI 는 kitti_eval.log·frames_gt/)
# 데이터는 먼저 ./scripts/download_data.sh 로 받는다.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
KD=data/kitti/2011_09_26/2011_09_26_drive_0005_sync
CALIB=data/kitti/2011_09_26
KITTI_K="721.5377 721.5377 609.5593 172.854"
PBC=data/person-bicycle-car-detection.mp4
CAR=data/car-detection.mp4
Q2="all cars, vans and trucks|all pedestrians and cyclists"            # 클래스별 질의 분해
ANCHOR="--repeat-stop --anchor2d --w-depth 3 --require-2d"            # 2D 앵커 보정
GUIDED="$ANCHOR --guided3d --nms-2d 0.6 --verify"                      # + 재질의 + NMS + 속성 검증
BEST="$GUIDED --guided-min-size 25"                                    # 권장 구성

kitti() {  # kitti <run> <vlm_cuboid 옵션...> : KITTI 0005 (2 fps, 31프레임)
  local run=$1; shift
  $PY vlm_cuboid.py --video $KD/image_02/data --seq-fps 10 --fps 2 --max-frames 40 \
    --intrinsics $KITTI_K "$@" --out outputs/$run
}
intel() {  # intel <run> <영상> <vlm_cuboid 옵션...> : Intel 샘플 (1 fps)
  local run=$1 video=$2; shift 2
  $PY vlm_cuboid.py --video "$video" --fps 1 --max-frames 60 "$@" --out outputs/$run
}
evaluate() {  # evaluate <run> [kitti_eval 옵션...]
  local run=$1; shift
  $PY kitti_eval.py --drive $KD --calib $CALIB --results outputs/$run/results.json --render "$@" \
    > outputs/$run/kitti_eval.log
  echo "[eval] outputs/$run/kitti_eval.log"
}

demo() {
  kitti demo_kitti --query "$Q2" $BEST
  evaluate demo_kitti
}

query() {
  kitti K1_kitti_en           --query "all vehicles and people"
  kitti K2_kitti_en_Kprompt   --query "all vehicles and people" --intrinsics-in-prompt
  kitti K3_kitti_ko           --query "차량과 사람 모두"
  kitti K4_kitti_people_only  --query "only pedestrians and cyclists (not cars)"
  kitti K5_kitti_en_norepeat  --query "all vehicles and people" --no-repeat-ngram 30
  kitti K6_kitti_decomposed   --query "$Q2" --repeat-stop
  for r in K1_kitti_en K2_kitti_en_Kprompt K3_kitti_ko K4_kitti_people_only K5_kitti_en_norepeat K6_kitti_decomposed; do
    evaluate $r --sweep   # --sweep: 각도 해석 6가지 비교 (§5.1)
  done
  intel I1_pbc_all       $PBC --query "all cars and people" \
    --video-question "List every time range (in seconds) in which a car, a person, or a bicycle is visible, and say which."
  intel I2_pbc_white_car $PBC --query "the white car"
  intel I3_car_red       $CAR --query "the red car"
}

anchor() {
  # 3D·2D 원시 출력을 한 번 저장한 뒤, 보정 변형은 anchor_refine.py 로 오프라인 재적용
  kitti K7_kitti_anchor2d --query "$Q2" --repeat-stop --anchor2d
  local R=outputs/K7_kitti_anchor2d/results.json
  $PY anchor_refine.py --results $R --none                                  --out outputs/K7v_none
  $PY anchor_refine.py --results $R --w-depth inf                           --out outputs/K7v_zfix
  $PY anchor_refine.py --results $R --w-depth 3                             --out outputs/K7v_wd3
  $PY anchor_refine.py --results $R --w-depth 1                             --out outputs/K7v_wd1
  $PY anchor_refine.py --results $R --w-depth 0.3                           --out outputs/K7v_wd03
  $PY anchor_refine.py --results $R --w-depth 3 --require-2d                --out outputs/K7v_wd3_req
  $PY anchor_refine.py --results $R --w-depth inf --require-2d              --out outputs/K7v_zfix_req
  $PY anchor_refine.py --results $R --w-depth 3 --require-2d --fill-missing --out outputs/K7v_wd3_req_fill
  for v in none zfix wd3 wd1 wd03 wd3_req zfix_req wd3_req_fill; do evaluate K7v_$v; done
  intel I1a_pbc_all       $PBC --query "all cars and people" $ANCHOR
  intel I2a_pbc_white_car $PBC --query "the white car" $ANCHOR
  intel I3a_car_red       $CAR --query "the red car" $ANCHOR
  intel I1b_pbc_decomposed $PBC --query "all cars|all people and cyclists" $ANCHOR
}

verify() {
  # 검증 전 후보(cuboids_preverify, p_yes)도 저장되므로 임계값 비교는 오프라인으로 가능
  intel V1_pbc_white_car $PBC --query "the white car" $ANCHOR --verify
  intel V2_car_red       $CAR --query "the red car" $ANCHOR --verify
  intel V3_pbc_cyclist   $PBC --query "the person riding a bicycle" $ANCHOR --verify
  kitti V4_kitti_white_van --query "the white van" $ANCHOR --verify
  kitti V5_kitti_cyclist   --query "the person riding a bicycle" $ANCHOR --verify
  # 앵커 보정 없이 검증만 쓰는 경우
  intel V1n_pbc_white_car_verifyonly $PBC --query "the white car" --repeat-stop --verify
  intel V2n_car_red_verifyonly       $CAR --query "the red car" --repeat-stop --verify
}

recall() {
  # K8: 재질의 + 평균 크기 fallback (NMS 없음). fallback 유무는 cuboids 의 source 로 구분해 분석
  kitti K8_kitti_guided --query "$Q2" $ANCHOR --guided3d --fill-missing --verify
  evaluate K8_kitti_guided
  # K9: 재질의 + 2D NMS + 속성 검증 (fallback 없음)
  kitti K9_kitti_guided_nms --query "$Q2" $GUIDED
  evaluate K9_kitti_guided_nms
  intel V3g_pbc_cyclist $PBC --query "the person riding a bicycle" $ANCHOR --guided3d --fill-missing --verify
  intel I1g_pbc_all     $PBC --query "all cars|all people and cyclists" $ANCHOR --guided3d --fill-missing --verify
}

latency() {
  kitti K10_kitti_fast   --query "$Q2" $BEST              # 최소 크기 25 px + 첫 객체 조기 종료
  kitti K11_kitti_batch8 --query "$Q2" $BEST --batch 8    # + 배치 생성
  kitti K12_kitti_batch2 --query "$Q2" $BEST --batch 2    # 묶음 구성만 다름 → 실행 간 변동 추정
  for r in K10_kitti_fast K11_kitti_batch8 K12_kitti_batch2; do evaluate $r; done
}

case "${1:-}" in
  demo|query|anchor|verify|recall|latency) "$1" ;;
  all) query; anchor; verify; recall; latency ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
