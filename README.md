# 스마트폰 영상으로 만드는 파노라마

같은 놀이터를 제자리에서 회전하며 촬영한 Set 1과 옆으로 이동하며 촬영한 Set 2를 비교한다. Harris와 SIFT로 특징점을 검출하고 동일한 기본 SIFT 기술자로 대응점을 구한다. 인접 프레임 사이의 호모그래피를 추정해 기준 프레임에 맞춘 뒤, 역방향 워핑과 선형 블렌딩으로 파노라마를 만든다.

## 최종 파노라마 결과

### Set 1 — 제자리 회전 촬영

SIFT 검출기, 중간 기준 프레임, 블렌딩 폭 50 px를 적용한 최종 결과이다.

![Set 1 Panorama](results/e6/sift_50.png)

### Set 2 — 측면 이동 촬영

동일한 파이프라인을 적용했으며, 시차로 인한 정렬 오차와 이중상이 발생하였다.

![Set 2 Panorama](results/e9/sift_panorama.png)

## 실행 환경과 입력 확인

명령은 모두 `run.py`가 있는 저장소 최상위 폴더에서 실행한다. 아래 예시는 Windows PowerShell과 Python 3.11 기준이다. 새 환경에서는 먼저 [requirements.txt](requirements.txt)의 패키지를 설치한다. 기존 실행 환경이 준비돼 있으면 입력 확인 명령만 실행하면 된다.

```powershell
py -3.11 -m pip install -r requirements.txt
```

```powershell
py -3.11 -m experiment.experiments --check
```

`--check`는 실험 모듈, 프레임 목록과 파일 유무, 체크포인트 형식과 범위, E7 폴더의 프레임 간격과 공통 프레임을 검사한다. 결과를 생성하거나 기존 통계 파일을 변경하지 않는다.

| 입력 | 저장 위치와 구성 |
| --- | --- |
| 원본 동영상 | `set1.mp4`, `set2.mp4` |
| 기본 프레임 | `set1_frames/` 3장, `set2_frames/` 2장. 각 폴더에 추출기가 생성한 `summary.json`과 JPG가 들어 있다. |
| E3 평가점 | `checkpoints_set1.json`의 `0-1`, `1-2`에 각각 5쌍 |
| E9 평가점 | `checkpoints_set2.json`의 `0-1`에 5쌍 |
| E7 추가 프레임 | `set1_every5/`, `set1_every15/`, `set1_every30/`, `set1_every60/`에 각각 77장, 26장, 13장, 7장과 각 폴더의 `summary.json` |

수동점의 한 행은 앞 프레임과 다음 프레임에서 같은 지점을 표시한 `[x, y, x', y']`이다. 평가에는 1280 × 720으로 추출한 프레임의 좌표를 사용한다. 모델 추정에는 자동 매칭점만 사용한다.

## 실험별 재현 명령

각 명령은 해당 실험의 입력에서 시작한다. 다른 실험을 먼저 실행할 필요가 없다. 같은 실험을 다시 실행하면 해당 결과 파일이 갱신된다.

| 실험 | 명령 | 주요 통계 |
| --- | --- | --- |
| E1a 검출기 | `py -3.11 -m experiment.experiments --e1a` | 인접 쌍의 인라이어 수, 축소본 정답 수와 정밀도 |
| E1b 기술자 | `py -3.11 -m experiment.experiments --e1b` | 성분 제한과 RootSIFT의 추가·제거 효과 |
| E2 거리 비율 | `py -3.11 -m experiment.experiments --e2` | 매칭 수, 인라이어 비율, 최선 표본의 회차와 추정 필요 횟수 |
| E3 호모그래피 | `py -3.11 -m experiment.experiments --e3` | 정규화 및 재추정에 따른 다섯 점의 재투영 오차 |
| E4 RANSAC | `py -3.11 -m experiment.experiments --e4` | 반복 횟수와 임계값별 인라이어 수의 평균과 분산 |
| E5 워핑 | `py -3.11 -m experiment.experiments --e5` | 투영된 영역 안의 빈 픽셀 수 |
| E6 블렌딩 | `py -3.11 -m experiment.experiments --e6` | 폭에 따른 경계 단차와 잔상 |
| E7 추출 간격 | `py -3.11 -m experiment.experiments --e7` | 인접 쌍별 인라이어 수와 끝점 상대 누적 오차 |
| E8 기준 프레임 | `py -3.11 -m experiment.experiments --e8` | 양 끝 프레임의 면적 변화와 캔버스 크기 |
| E9 시차 | `py -3.11 -m experiment.experiments --e9` | Set 2의 수동점별 재투영 오차와 영상 정렬 실패 위치 |

각 실험의 비교 그림은 `results/<실험명>/comparison.png`다. E1a는 `adjacent.csv`와 `downscaled.csv`, E1b~E9는 `scores.csv`에 주요 통계를 저장한다. E4의 `trials.csv`, E7의 `pairs.csv`와 `reference.csv`, E9의 `points.csv`에서 세부 계산을 확인할 수 있다. E7의 오차는 별도 추정 경로와 비교한 값이다. 네 간격의 끝점을 통일할 때는 원본 360번에서 구한 `common_drift_px`를 사용한다.

## 파노라마 파일

| 대상 | 생성 명령 | 결과 위치 |
| --- | --- | --- |
| Set 1 | 위의 E6 | `results/e6/harris_50.png`, `results/e6/sift_50.png` |
| Set 2 | 위의 E9 | `results/e9/harris_panorama.png`, `results/e9/sift_panorama.png` |

Set 1은 가운데 프레임을 기준으로 하고 블렌딩 폭을 50 px로 설정한 결과를 비교한다. Set 2에서는 시차로 인한 어긋남을 관찰한다. E9 비교 그림의 50% 중첩 화면과 폭 50 px로 블렌딩한 파노라마는 서로 다른 출력이다.

### Set 1의 중간 단계도 저장하려면

아래 순서로 실행한다. 특징점, 기술자, 매칭, 호모그래피, 프레임 배치, 워핑, 블렌딩 결과가 순서대로 저장된다.

```powershell
py -3.11 run.py --step1 --visualize
py -3.11 sift.py --visualize
py -3.11 descriptor.py
py -3.11 matching.py --ratio 0.75 --visualize
py -3.11 homography.py --ratio 0.75 --visualize
py -3.11 chaining.py --ratio 0.75 --reference middle --visualize
py -3.11 warping.py --ratio 0.75 --reference middle
py -3.11 blending.py --ratio 0.75 --reference middle --band 50
```

마지막 단계는 `results/blending/ratio_0.75/middle/`에 두 파노라마를 저장한다.

### 원본 동영상에서 다시 추출하려면

기존 프레임과 통계를 보존하려면 별도 복사본에서 실행한다. 추출 후 기본 프레임의 원본 번호가 Set 1의 경우 5, 170, 315이고 Set 2는 0, 266인지 확인한다. 원본 번호나 해상도가 바뀌면 기존 수동점과 맞지 않을 수 있다.

```powershell
py -3.11 extract_frames.py set1.mp4 -o set1_frames
py -3.11 extract_frames.py set2.mp4 --set 2 -o set2_frames
py -3.11 extract_frames.py set1.mp4 --every 5 -o set1_every5
py -3.11 extract_frames.py set1.mp4 --every 15 -o set1_every15
py -3.11 extract_frames.py set1.mp4 --every 30 -o set1_every30
py -3.11 extract_frames.py set1.mp4 --every 60 -o set1_every60
```

## 구현과 참고 자료

기본 알고리즘은 NumPy와 `numpy.linalg`로 구현했다. 기본 처리 코드에서 OpenCV는 파일 입출력, 색 변환, 결과 표시용 도형과 문자 그리기에 사용한다. `extract_frames.py`와 `test_pairs.py`는 수업 제공 파일이다. E1a와 E1b의 변환 쌍 생성 및 정답 판정에는 `test_pairs.py`를 사용한다.

- Computer Vision 강의 5~7. Harris, SIFT, 특징점 매칭과 파노라마.
- D. G. Lowe (2004), [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), §6.1. E1b의 성분 제한과 재정규화.
- R. Arandjelović and A. Zisserman (2012), [Three Things Everyone Should Know to Improve Object Retrieval](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf). E1b의 RootSIFT.
- O. Chum (2005), [Two-View Geometry Estimation by Random Sample and Consensus](https://cmp.felk.cvut.cz/~matas/papers/chum-phd05.pdf), 3장. E2의 반복 횟수 추정.
- R. Hartley and A. Zisserman (2004), [Multiple View Geometry in Computer Vision](https://doi.org/10.1017/CBO9780511811685.007), 4장. E3의 좌표 정규화.
