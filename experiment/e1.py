import argparse
from pathlib import Path

import cv2
import numpy as np
from homography import ransac
from matching import match_descriptors
from run import FRAMES, ROOT, read_photo
from test_pairs import ANGLES, FACTORS, correct_matches, downscaled_copy, rotated_copy

from .common import DETECTORS, ITERATIONS, RATIO, SEED, THRESHOLD, features, frame_list, percent, save_csv

TOL = 2.0


def measure(first, second, T=None):
    xy_a, a = first
    xy_b, b = second
    pairs = match_descriptors(a, b, ratio=RATIO)
    if T is not None:
        ok = correct_matches(xy_a, xy_b, pairs, T, tol=TOL)
    else:
        src, dst = xy_a[pairs[:, 0]], xy_b[pairs[:, 1]]
        try:
            model = ransac(src, dst, iterations=ITERATIONS, threshold=THRESHOLD, seed=SEED)
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f"인라이어 추정 불가 | {error}")
            return len(pairs), None, None
        ok = model["inliers"]
    return len(pairs), int(ok.sum()), float(ok.mean()) if len(ok) else None


def draw_comparison(path, frame, adjacent, scaled):
    ink, muted = (57, 42, 19), (112, 92, 72)
    colors = {"Harris": (157, 89, 31), "SIFT": (47, 101, 184)}
    height = 312 + 55 * (len(adjacent) + len(scaled))
    canvas = np.full((height, 1300, 3), 255, np.uint8)

    def label(x, y, text, size=0.78, color=ink):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 2, cv2.LINE_AA)

    label(36, 52, "E1a   /   Harris and SIFT", 1.12)
    label(789, 48, f"Set 1     /     Ratio test {RATIO}", 0.83, muted)

    def section(y, title, counts, metric, records):
        cv2.rectangle(canvas, (24, y), (1275, y + 58), (245, 240, 234), -1)
        label(38, y + 38, title, 0.74)
        label(506, y + 38, counts, 0.69)
        label(836, y + 38, metric, 0.74)
        y += 58
        for i, (pair, detector, total, hits, rate) in enumerate(records):
            color = colors[detector]
            if i % 2 == 0:
                label(40, y + 64, pair)
            label(310, y + 36, detector, 0.76, color)
            value = "N/A" if hits is None else str(hits)
            label(506, y + 36, f"{value} / {total}")
            cv2.rectangle(canvas, (836, y + 17), (1126, y + 35), (242, 239, 235), -1)
            if rate:
                cv2.rectangle(canvas, (836, y + 17), (836 + round(290 * rate), y + 35), color, -1)
            label(1150, y + 36, percent(rate), 0.75, color)
            y += 55
            if i % 2:
                cv2.line(canvas, (36, y), (1260, y), (232, 228, 224), 1)
        return y

    y = section(79, "Adjacent frames   /   RANSAC", "Inliers / matches", "Inlier ratio", adjacent)
    y = section(y + 34, f"Downscaled   /   {frame}", "Correct / matches", "Precision", scaled)
    label(38, y + 48, f"RANSAC error < {THRESHOLD:g} px     /     Known transform error < {TOL:g} px in the copy", 0.69, muted)
    ok, data = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(f"비교 그림 저장 실패 {path}")
    path.write_bytes(data.tobytes())


def e1a():
    frames = frame_list()
    names = [Path(f["file"]).stem for f in frames]
    ref = len(frames) // 2
    out = ROOT / "results" / "e1a"
    out.mkdir(parents=True, exist_ok=True)

    originals = []
    for i, frame in enumerate(frames):
        print(f"{names[i]} 특징점 검출 및 기술자 계산 중")
        photo = read_photo(FRAMES / frame["file"])
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
        if i == ref:
            source = gray
        originals.append({d: features(gray, d) for d in DETECTORS})

    adjacent, scaled = [], []
    real_rows, copy_rows = [], []
    for i in range(len(frames) - 1):
        pair = f"{names[i][-3:]} -> {names[i + 1][-3:]}"
        for d in DETECTORS:
            n, count, rate = measure(originals[i][d], originals[i + 1][d])
            adjacent.append((pair, d, n, count, rate))
            real_rows.append([names[i], names[i + 1], d, RATIO, n, count, rate,
                              ITERATIONS, THRESHOLD, SEED])
            hit = count if count is not None else "N/A"
            print(f"{pair} | {d} | 추정 인라이어 {hit}/{n} ({percent(rate)})")

    print(f"축소 기준 | {names[ref]}.jpg")
    for factor in FACTORS:
        small, T = downscaled_copy(source, factor)
        for d in DETECTORS:
            target = features(small, d)
            n, count, rate = measure(originals[ref][d], target, T)
            scaled.append((f"{factor:g}x", d, n, count, rate))
            copy_rows.append([names[ref], factor, small.shape[1], small.shape[0], d,
                              RATIO, len(originals[ref][d][0]), len(target[0]), n, count, rate, TOL])
            print(f"{factor:g}배 축소 | {d} | 정답 {count}/{n} | 정밀도 {percent(rate)}")

    save_csv(out / "adjacent.csv",
             ["frame_a", "frame_b", "detector", "ratio", "matches", "ransac_inliers",
              "inlier_ratio", "iterations", "threshold_px", "seed"], real_rows)
    save_csv(out / "downscaled.csv",
             ["frame", "factor", "width", "height", "detector", "ratio", "described_a",
              "described_b", "matches", "correct", "precision", "tol_px"], copy_rows)
    draw_comparison(out / "comparison.png", names[ref], adjacent, scaled)
    print(f"저장 위치 | {out}")


VERSIONS = ("Base", "Clip", "Clip+Root", "Root")


def variant(feature, name):
    xy, desc = feature
    if "Clip" in name:
        desc = np.minimum(desc, 0.2)
        desc = desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    if "Root" in name:
        desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-12))
    return xy, desc


def draw_e1b(path, frame, tests):
    ink, blue = (57, 42, 19), (145, 86, 26)
    canvas = np.full((215 + len(tests) * 105, 1380, 3), 255, np.uint8)

    def text(x, y, s, size=0.77, color=ink):
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

    text(30, 48, "E1b   /   SIFT descriptor", 1.08)
    text(695, 45, f"{frame}   /   Ratio {RATIO}   /   Error < {TOL:g} px", 0.76)
    cv2.rectangle(canvas, (20, 76), (1360, 133), (245, 240, 234), -1)
    text(32, 114, "Transform")
    for j, name in enumerate(VERSIONS):
        text(288 + 270 * j, 114, name, 0.85)
    for i, (label, scores) in enumerate(tests):
        y = 134 + i * 105
        text(32, y + 58, label)
        for j, name in enumerate(VERSIONS):
            n, hits, rate = scores[name]
            x = 288 + 270 * j
            text(x, y + 36, f"{hits} / {n}")
            cv2.rectangle(canvas, (x, y + 60), (x + 125, y + 73), (242, 239, 235), -1)
            if rate:
                cv2.rectangle(canvas, (x, y + 60), (x + round(rate * 125), y + 73), blue, -1)
            text(x + 138, y + 76, percent(rate), 0.66, blue)
        cv2.line(canvas, (25, y + 101), (1355, y + 101), (231, 224, 219), 1)
    text(32, len(canvas) - 31, "Correct / matches     |     Bar = precision     |     Clip = cap at 0.2 + L2     |     Root = L1 + square root", 0.67)
    ok, raw = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(path)
    path.write_bytes(raw.tobytes())


def e1b():
    frames = frame_list()
    path = FRAMES / frames[len(frames) // 2]["file"]
    gray = cv2.cvtColor(read_photo(path), cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
    out = ROOT / "results" / "e1b"
    out.mkdir(parents=True, exist_ok=True)
    print(f"E1b | 기준 {path.name} | Ratio {RATIO}")
    first = features(gray, "SIFT")
    tests, rows, changes = [], [], []
    cases = [(f"Scale 1/{f:g}", downscaled_copy, f) for f in FACTORS]
    cases += [(f"Rotate {a} deg", rotated_copy, a) for a in ANGLES]
    for label, transform, value in cases:
        copy, T = transform(gray, value)
        second = features(copy, "SIFT")
        scores = {}
        for name in VERSIONS:
            scores[name] = measure(variant(first, name), variant(second, name), T)
            n, hits, rate = scores[name]
            rows.append([path.name, label, name, RATIO, TOL, len(first[0]), len(second[0]),
                         n, hits, rate])
            print(f"{label} | {name} | 정답 {hits}/{n} | 정밀도 {percent(rate)}")
        tests.append((label, scores))

        for action, before, after in [("add_clip", "Base", "Clip"),
                                      ("add_root", "Clip", "Clip+Root"),
                                      ("remove_clip", "Clip+Root", "Root"),
                                      ("remove_root", "Clip+Root", "Clip")]:
            _, a, p = scores[before]
            _, b, q = scores[after]
            delta = None if p is None or q is None else round(100 * (q - p), 6)
            changes.append([label, action, before, after, b - a, delta])

    save_csv(out / "scores.csv",
             ["frame", "transform", "version", "ratio", "tol_px", "described_a",
              "described_b", "matches", "correct", "precision"], rows)
    save_csv(out / "changes.csv",
             ["transform", "change", "before", "after", "delta_correct", "delta_precision_pp"],
             changes)
    draw_e1b(out / "comparison.png", path.stem, tests)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='E1a 검출기 비교와 E1b SIFT 기술자 개선 실험.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--e1a", action="store_true")
    group.add_argument("--e1b", action="store_true")
    args = parser.parse_args()
    e1a() if args.e1a else e1b()
