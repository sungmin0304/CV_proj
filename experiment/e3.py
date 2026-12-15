from pathlib import Path

import cv2
import numpy as np
from homography import dlt, reprojection_errors
from run import ROOT

from .common import ITERATIONS, RATIO, SEED, THRESHOLD, base_matches, frame_list, load_checkpoints, save_csv


def best_four_points(src, dst, samples, normalize):
    best = None
    best_score = (0, -np.inf)
    for ids in samples:
        try:
            H4 = dlt(src[ids], dst[ids], normalize=normalize)
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = reprojection_errors(H4, src, dst)
        mask = errors < THRESHOLD
        count = int(mask.sum())
        if count < 4:
            continue
        score = (count, -errors[mask].mean())
        if score > best_score:
            best_score = score
            best = H4, mask, ids
    return best


def compare_homographies(src, dst, checks):
    rng = np.random.default_rng(SEED)
    samples = [rng.choice(len(src), 4, replace=False) for _ in range(ITERATIONS)] if len(src) >= 4 else []
    for normalize in (False, True):
        norm = "on" if normalize else "off"
        best = best_four_points(src, dst, samples, normalize)
        if best is None:
            for name in ("4-point", "Refit"):
                yield norm, name, None, [None] * 5, None, "", None, "no_model"
            continue

        H4, mask, ids = best
        sample = " ".join(str(i) for i in ids)
        try:
            refit = dlt(src[mask], dst[mask], normalize=normalize)
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"정규화 {norm} | 전체 인라이어 재추정 실패 | {exc}")
            refit = None
        for name, H, count in [("4-point", H4, 4), ("Refit", refit, int(mask.sum()))]:
            if H is None:
                yield norm, name, count, [None] * 5, None, sample, None, "refit_failed"
                continue
            support = int((reprojection_errors(H, src, dst) < THRESHOLD).sum())
            errors = reprojection_errors(H, checks[:, :2], checks[:, 2:])
            valid = np.isfinite(errors)
            mean = float(errors.mean()) if valid.all() else None
            values = [float(e) if ok else None for e, ok in zip(errors, valid)]
            status = "weak_support" if support < 4 else "ok"
            if mean is None:
                status = "invalid_projection"
            yield norm, name, count, values, mean, sample, support, status


def draw_e3(path, rows):
    ink, muted = (55, 41, 20), (104, 86, 68)
    colors = {"4-point": (157, 92, 37), "Refit": (91, 116, 0)}
    step = 57
    height = 266 + step * len(rows)
    img = np.full((height, 1580, 3), 255, np.uint8)

    def label(x, y, text, color=ink, size=0.72):
        cv2.putText(img, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 2, cv2.LINE_AA)

    def distance(x):
        if x is None:
            return "N/A"
        return f"{x:.2f}" if x < 10000 else f"{x:.1e}"

    label(30, 52, "E3   /   Homography", ink, 1.15)
    label(635, 48, f"Set 1    /    Ratio {RATIO}    /    {ITERATIONS} trials    /    {THRESHOLD:g} px    /    Seed {SEED}", muted)
    img[78:138, 20:-20] = (245, 240, 234)
    headers = ["Frames", "Detector", "Norm", "Model", "Fit pairs", "P1", "P2", "P3", "P4", "P5", "Mean (px)"]
    for x, header in zip([32, 207, 365, 475, 615, 764, 867, 970, 1073, 1176, 1295], headers):
        label(x, 117, header)
    maximum = max(row[11] or 0 for row in rows)
    for j, row in enumerate(rows):
        a, b, detector, norm, name, count = row[:6]
        y = 178 + step * j
        if j % 4 == 0:
            if j:
                img[y - 39:y - 37, 20:-20] = (222, 212, 198)
            label(32, y, f"{a[-3:]} -> {b[-3:]}", ink, 0.67)
            label(207, y, detector)
        color = colors[name]
        label(365, y, norm)
        label(475, y, name + ("*" if row[-1] == "weak_support" else ""), color)
        label(615, y, count if count is not None else "N/A")
        for k, value in enumerate(row[6:11]):
            label(764 + 103 * k, y, distance(value), ink, 0.65)
        mean = row[11]
        img[y - 13:y + 2, 1295:1435] = (239, 234, 229)
        if mean:
            img[y - 13:y + 2, 1295:1295 + max(1, round(140 * mean / maximum))] = color
        label(1457, y, distance(mean), color)
    label(30, height - 72, "P1-P5 = distances in pixels at the five manual check points, in JSON order.    Lower mean is better.", muted, 0.68)
    label(30, height - 29, "Norm = coordinate normalization.    Fit pairs = matches used to fit H.    * = fewer than 4 inliers after refitting.    N/A = unavailable.", muted, 0.63)
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def e3():
    frames = frame_list()
    checks = load_checkpoints(frames)
    out = ROOT / "results" / "e3"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, detector, src, dst in base_matches(frames):
        key = f"{i}-{i + 1}"
        a, b = [Path(f["file"]).stem for f in frames[i:i + 2]]
        print(f"\n{a} -> {b} | {detector} | 자동 매칭 {len(src)}쌍 | 수동 평가점 5쌍")
        for norm, name, count, points, mean, sample, support, status in compare_homographies(src, dst, checks[key]):
            rows.append([a, b, detector, norm, name, count, *points, mean, len(src),
                         RATIO, ITERATIONS if len(src) >= 4 else 0, THRESHOLD, SEED, sample, support, status])
            value = "계산 불가" if mean is None else f"{mean:.3f} px"
            if status == "weak_support":
                value += " (재추정 후 인라이어 4쌍 미만)"
            print(f"정규화 {norm:3} | {name:7} | 평균 재투영 오차 {value}")

    save_csv(out / "scores.csv",
             ["frame_a", "frame_b", "detector", "normalize", "model", "fit_pairs",
              "p1_px", "p2_px", "p3_px", "p4_px", "p5_px", "mean_error_px", "matches",
              "ratio", "iterations", "threshold_px", "seed", "sample_indices_0_based", "inliers", "status"], rows)
    draw_e3(out / "comparison.png", rows)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    e3()
