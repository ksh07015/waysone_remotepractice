#!/usr/bin/env bash
# 테스트 데이터 다운로드 (저장소에는 포함하지 않음)
#  - Intel IoT sample-videos: 부감 CCTV 영상 2종
#  - KITTI raw 2011_09_26_drive_0005: 영상 + tracklet 정답 + 카메라 calib
#    KITTI 는 CC BY-NC-SA 3.0 (비상업 용도) — https://www.cvlibs.net/datasets/kitti/raw_data.php
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/kitti && cd data

V=https://github.com/intel-iot-devkit/sample-videos/raw/master
for f in person-bicycle-car-detection.mp4 car-detection.mp4; do
  [ -f "$f" ] || curl -sSfLO "$V/$f"
done

cd kitti
B=https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data
curl -sSfLO $B/2011_09_26_calib.zip
curl -sSfLO $B/2011_09_26_drive_0005/2011_09_26_drive_0005_sync.zip
curl -sSfLO $B/2011_09_26_drive_0005/2011_09_26_drive_0005_tracklets.zip
for z in *.zip; do unzip -oq "$z"; done
rm -f *.zip
echo "done: $(pwd)"
