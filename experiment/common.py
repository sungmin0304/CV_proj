import csv
import json

import cv2
import numpy as np
from descriptor import describe
from harris import detect_harris
from homography import ransac
from matching import match_descriptors
from run import FRAMES, ROOT, read_photo
from sift import detect_sift

RATIO = 0.75
ITERATIONS, THRESHOLD, SEED = 500, 3.0, 42
DETECTORS = ("Harris", "SIFT")


def frame_list(folder=FRAMES):
    summary = folder / "summary.json"
    if not summary.is_file():
        raise SystemExit(f"추출 정보 파일이 없습니다. {summary}")
    try:
        frames = json.loads(summary.read_text(encoding="utf-8-sig"))["saved"]
        if len(frames) < 2:
            raise SystemExit(f"{folder.name}에 인접 프레임이 두 장 이상 필요합니다.")
        for f in frames:
            if f["width"] < 2 or f["height"] < 2:
                raise ValueError(f["file"])
            if not (folder / f["file"]).is_file():
                raise SystemExit(f"파일이 없습니다. {folder / f['file']}")
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"{summary}의 saved 항목을 확인하세요. {exc}") from None
    return frames


def output_dir(name):
    out = ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def features(gray, detector):
    if detector == "Harris":
        xy, _ = detect_harris(gray)
        layers = None
    else:
        points = detect_sift(gray)
        xy, layers = points[:, :2], points[:, 3:5]
    indices, _, desc = describe(gray, xy, layers)
    return xy[indices], desc


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def save_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def load_checkpoints(frames, filename="checkpoints_set1.json"):
    path = ROOT / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise SystemExit(f"체크포인트 파일을 찾지 못했습니다. {path}") from None
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{path.name}의 UTF-8 인코딩과 JSON 형식을 확인하세요. {exc}") from None

    checks = {}
    for i, (a, b) in enumerate(zip(frames, frames[1:])):
        key = f"{i}-{i + 1}"
        if not isinstance(data, dict) or key not in data:
            raise SystemExit(f'{path.name}에 "{key}" 항목이 필요합니다.')
        try:
            pts = np.asarray(data[key], dtype=float)
        except (ValueError, TypeError, OverflowError):
            raise SystemExit(f"{key} 항목에 [x, y, x', y'] 형태로 숫자 네 개씩 입력하세요.") from None
        if pts.shape != (5, 4) or not np.isfinite(pts).all():
            raise SystemExit(f"{key}에는 [x, y, x', y'] 형식의 좌표가 정확히 다섯 쌍 필요합니다.")
        limits = [a["width"], a["height"], b["width"], b["height"]]
        outside = np.flatnonzero(((pts < 0) | (pts >= limits)).any(axis=1))
        if len(outside):
            raise SystemExit(f"{key}의 {outside[0] + 1}번째 점이 추출된 프레임 범위를 벗어났습니다. "
                             f"두 이미지 크기 {limits[0]}x{limits[1]}, {limits[2]}x{limits[3]}")
        checks[key] = pts
    return checks


def frame_features(path):
    gray = cv2.cvtColor(read_photo(path), cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
    return {d: features(gray, d) for d in DETECTORS}


def matched_points(first, second):
    xa, da = first
    xb, db = second
    pairs = match_descriptors(da, db, ratio=RATIO)
    return xa[pairs[:, 0]], xb[pairs[:, 1]]


def base_matches(frames, folder=FRAMES):
    previous = None
    for i, frame in enumerate(frames):
        path = folder / frame["file"]
        print(f"{path.name} | 기본 기술자 계산 중", flush=True)
        current = frame_features(path)
        if previous is not None:
            for detector in DETECTORS:
                src, dst = matched_points(previous[detector], current[detector])
                yield i - 1, detector, src, dst
        previous = current


def estimate(src, dst):
    return ransac(src, dst, iterations=ITERATIONS, threshold=THRESHOLD,
                  seed=SEED, normalize=True)


def set1_geometry(frames):
    pairs = {d: [] for d in DETECTORS}
    for i, d, src, dst in base_matches(frames):
        try:
            pairs[d].append(estimate(src, dst)["H"])
        except (ValueError, np.linalg.LinAlgError) as exc:
            pairs[d].append(None)
            print(f"{d} {i} -> {i + 1} 변환 추정 실패 | {exc}")
    return pairs


def layout(frames, pairs, ref):
    from chaining import chain_homographies, make_canvas
    if any(H is None for H in pairs):
        raise ValueError("인접 변환이 한 개 이상 없습니다.")
    sizes = [(f["width"], f["height"]) for f in frames]
    H_ref = chain_homographies(pairs, ref)
    _, canvas, size, corners = make_canvas(H_ref, sizes)
    return canvas, tuple(map(int, size)), corners


def check_canvas(size, count):
    w, h = size
    if min(size) < 1 or w * h * max(count, 3) > 75_000_000:
        raise ValueError(f"워핑을 생략할 캔버스 크기 {w} x {h} px")


def warp_all(photos, matrices, size):
    from warping import inverse_warp
    check_canvas(size, len(photos))
    w, h = size
    warped = np.empty((len(photos), h, w, 3), dtype=np.uint8)
    masks = np.empty((len(photos), h, w), dtype=bool)
    for i, (photo, H) in enumerate(zip(photos, matrices)):
        warped[i], masks[i] = inverse_warp(photo, H, size, method="bilinear")
        if not masks[i].any():
            raise ValueError(f"프레임 {i}의 유효 영역이 없습니다.")
    return warped, masks


INK, MUTED = (55, 41, 20), (105, 86, 68)
BLUE, GREEN, RED = (154, 86, 28), (96, 114, 0), (39, 73, 180)


def label(img, x, y, value, size=0.68, color=INK, width=None):
    text = str(value)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if width is not None:
        text_width = cv2.getTextSize(text, font, size, 2)[0][0]
        size *= min(1.0, width / max(1, text_width))
    cv2.putText(img, text, (int(x), int(y)), font, size, color, 2, cv2.LINE_AA)


def figure(title, note, height, width=1600):
    img = np.full((height, width, 3), 255, np.uint8)
    label(img, 32, 52, title, 1.12, width=width // 2 - 42)
    label(img, width // 2, 48, note, 0.71, MUTED, width // 2 - 34)
    img[76:79, 28:-28] = (229, 222, 213)
    return img
