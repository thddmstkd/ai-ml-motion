# Assignment 3 – 3D Motion Data Post-Processing

BlazePose(MediaPipe)로 뽑은 3D 관절 데이터를 보정하고, 보정 전/후를 실험으로 비교합니다.

## 실행 순서

```bash
conda env create -f environment.yml -n ai_ml && conda activate ai_ml   # 이미 환경이 있으면 생략
pip install -r requirements.txt                # numpy<2 등 버전 고정
python scripts/p1_create_raw_keypoints.py      # 유튜브 영상 -> data/raw_keypoints/*.npz (제공 코드)
python scripts/p1_2_post_processing.py         # -> data/processed/*_raw.npy, *_target(제공 보정), *_refined(추가 보정) .npy/.csv
python scripts/p1_3_experiments.py             # 실험 A~J -> results_motion/experiments.txt, 그래프
python scripts/p1_4_render_compare.py          # 3D 비교 영상 results_motion/compare.mp4
```

`data/raw_keypoints`에 키포인트(.npz)가 들어 있으므로 p1(영상 다운로드)은 건너뛰고 p1_2부터 실행해도 됩니다.

- scipy.signal 대신 numpy로 직접 구현한 필터를 씁니다 (일부 Windows PC에서 보안 정책이 scipy DLL을 막음, scipy와 결과 동일 확인).
- `p1_2_post_processing.py`의 `VISUALIZE = True`로 바꾸면 viser(http://localhost:8080)에서 왼쪽 = 제공 보정, 오른쪽 = 최종을 같이 재생합니다.
- 결과 숫자는 `results_motion/experiments.txt`에서 확인할 수 있습니다 (PPT의 숫자와 같음).

## 영상 (data/raw_keypoints)

- 메인: 댄스 챌린지 'L를 가져가' (실험 A~G)
- 24식 태극권 '해저침': https://www.youtube.com/shorts/NXU2ot5UKQQ
- 실험 H에서 2개 전부 사용. 추출은 `scripts/p1_create_raw_keypoints.py`

## Unity 시각화 (보너스)

교수님 Unity 프로젝트(BlazePose 장면)를 그대로 사용. Play → World 선택 → CSV Loader로 `data/processed` 폴더 →
번호로 `_target.csv`(제공 보정) / `_refined.csv`(최종) 선택 → reset & play animation. human_scale은 5 그대로.

## 보정 방법

| 단계 | 함수 | 값 | 근거 |
|---|---|---|---|
| 제공 Height 보정 | `create_height_corrected_target` | – | 교수님 제공 코드 그대로 |
| 1. Hampel filter | `remove_outliers` | k = 5, n = 8, 최소 5cm | 실험 D, H: 튄 값만 교체. median은 정상 동작까지 깎아서 탈락, 5cm 기준은 흔들림이 작은 영상에서 너무 많이 바꾸는 문제 때문 |
| 2. Savitzky-Golay | `smooth_motion` | window 7, order 2 | 실험 C: 정답 있는 테스트에서 4/6/8Hz 어떤 가정에도 오차가 가장 덜 나쁨 |
| 3. 뼈 길이 고정 | `enforce_bone_lengths` | 중앙값, 좌우 평균 | 실험 E: 스무딩 뒤에 해야 길이 유지 |
| 4. 부드러운 ground로 Height 보정 | `height_correct_smooth_ground` | window 9 | 실험 A, B |
| 5. 마지막 가벼운 스무딩 | `smooth_motion` | window 5 | 실험 I: 3, 4단계가 다시 만든 작은 떨림 정리 |
| 6. Unity용 CSV만: 캐릭터 발 기준 바닥 | `unity_ground_fix` | human_scale 5, Ch03 캐릭터 | 실험 J: 교수님 Unity는 다리 길이를 캐릭터 뼈로 써서 데이터 발을 0에 맞춰도 캐릭터 발이 빠짐 |

## 평가 지표 (`p1_3_experiments.py`)

- jitter: 관절 가속도 평균 |p(t+1) − 2p(t) + p(t−1)| (mm/frame²), 작을수록 덜 떨림
- hip jitter: 골반 높이 가속도, 몸 전체가 위아래로 흔들리는 정도
- foot float: 낮은 발이 바닥(y=0)에서 떠 있는 평균 거리 (cm)
- bone CV: 팔/다리 길이의 표준편차 / 평균 (%)
- wrist kept: 손목 속도 상위 5%가 보정 후 얼마나 남았는지 (1 = 그대로)
- 정답 오차: 정답이 있는 합성 테스트(raw의 느린 성분 = 정답, 실제 노이즈 + 튐 추가)에서 보정 결과와 정답의 관절 위치 차이 (mm), 시드 5개
- 신뢰도: 영상을 4구간으로 나눠서 평균 ± 표준편차

## 파일

- `scripts/p1_2_post_processing.py` 보정 코드
- `scripts/p1_create_raw_keypoints.py` 영상 -> 키포인트 (교수님 제공 코드, url_list만 변경)
- `scripts/p1_3_experiments.py` 실험 A~J와 그래프
- `scripts/p1_4_render_compare.py` 3D 비교 영상
- `results_motion/` 결과 (experiments.txt, 그래프 png, Unity 캡처, 3D 비교 gif)
- `data/raw_keypoints/` 키포인트, `data/processed/` 보정 결과(.npy, Unity용 .csv)

원본 영상(`data/raw_videos`)은 올리지 않고 keypoint 파일만 올립니다.
