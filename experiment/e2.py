import cv2
import numpy as np
from homography import ransac
from matching import match_descriptors
from run import FRAMES, ROOT, read_photo

from .common import DETECTORS, ITERATIONS, SEED, THRESHOLD, features, frame_list, percent, save_csv


def n99(matches, inliers):
    if matches < 4 or inliers < 4:
        return None
    if inliers == matches:
        return 1
    q = 1.0
    for k in range(4):
        q *= (inliers - k) / (matches - k)
    return int(np.ceil(np.log(0.01) / np.log1p(-q)))


def best_trial(matches, sample):
    rng = np.random.default_rng(SEED)
    for trial in range(1, ITERATIONS + 1):
        if np.array_equal(rng.choice(matches, 4, replace=False), sample):
            return trial
    raise RuntimeError("homography.py의 난수 시드와 표본 추출 방식을 확인하세요.")


def ratio_sweep(first, second):
    xa, da = first
    xb, db = second
    pairs, d1, d2 = match_descriptors(da, db, ratio=None, return_distances=True)
    for ratio in (None, 0.6, 0.75, 0.9):
        if ratio is None:
            selected = pairs
        else:
            selected = pairs[np.isfinite(d2) & (d1 < ratio * d2)]
        n = len(selected)
        hits = rate = best = needed = None
        status = "too_few_matches"
        if n >= 4:
            src = xa[selected[:, 0]]
            dst = xb[selected[:, 1]]
            try:
                model = ransac(src, dst, iterations=ITERATIONS, threshold=THRESHOLD, seed=SEED)
            except (ValueError, np.linalg.LinAlgError) as exc:
                status = "no_model"
                print(f"RANSAC 추정 불가 | {exc}")
            else:
                hits = int(model["inliers"].sum())
                rate = hits / n
                best = best_trial(n, model["sample"])
                needed = n99(n, hits)
                status = "above_budget" if needed > ITERATIONS else "ok"
        yield ("off" if ratio is None else str(ratio)), n, hits, rate, best, needed, status


def draw_e2(path, rows):
    ink, muted = (55, 41, 20), (104, 86, 68)
    blue, teal, orange = (149, 88, 30), (95, 111, 0), (37, 81, 177)
    width, step = 1540, 61
    height = 264 + step * len(rows)
    img = np.full((height, width, 3), 255, np.uint8)

    def label(x, y, value, color=ink, size=0.76):
        s = "N/A" if value is None else str(value)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

    def bar(x, y, fraction, color):
        img[y - 13:y + 2, x:x + 160] = (239, 234, 229)
        if fraction:
            img[y - 13:y + 2, x:x + max(1, round(160 * fraction))] = color

    label(32, 51, "E2   /   Ratio test", ink, 1.17)
    label(645, 47, f"Set 1    /    Base descriptor    /    {ITERATIONS} trials    /    {THRESHOLD:g} px    /    Seed {SEED}", muted)
    img[78:138, 20:-20] = (245, 240, 234)
    for x, s in [(32, "Frames"), (216, "Detector"), (383, "Ratio"), (512, "Matches"),
                 (797, "Inliers"), (952, "Inlier ratio"), (1240, "Best"), (1365, "N99")]:
        label(x, 117, s)
    most = max(1, max(r[4] for r in rows))
    for j, row in enumerate(rows):
        a, b, detector, ratio, n, hits, rate, best, needed, status = row[:10]
        y = 178 + step * j
        if j % 4 == 0:
            if j:
                img[y - 41:y - 39, 20:-20] = (222, 212, 198)
            label(32, y, f"{a[-3:]} -> {b[-3:]}", ink, 0.69)
            label(216, y, detector)
        label(383, y, ratio)
        bar(512, y, n / most, blue)
        label(686, y, n, blue)
        label(797, y, hits)
        bar(952, y, rate, teal)
        label(1122, y, percent(rate), teal, 0.7)
        label(1240, y, best)
        value = f"{needed:.2e}" if needed and needed >= 10000000 else needed
        label(1365, y, value, orange if status == "above_budget" else ink, 0.73)
    label(32, height - 71, "Best = trial that supplied the winning sample.    N99 = estimated trials for a 99% chance of an all-inlier sample.", muted, 0.68)
    label(32, height - 28, f"Orange = N99 exceeds {ITERATIONS} trials.    N/A = no valid model.    Off = nearest neighbor without a ratio test.", muted, 0.68)
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def e2():
    frames = frame_list()
    out = ROOT / "results" / "e2"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    previous, prev_name = None, None
    for frame in frames:
        path = FRAMES / frame["file"]
        print(f"{path.name} | E1a와 같은 기본 기술자 계산 중")
        gray = cv2.cvtColor(read_photo(path), cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
        current = {d: features(gray, d) for d in DETECTORS}
        if previous is not None:
            for d in DETECTORS:
                print(f"\n{prev_name} -> {path.stem} | {d}")
                for record in ratio_sweep(previous[d], current[d]):
                    ratio, n, hits, rate, best, needed, _ = record
                    trials = ITERATIONS if n >= 4 else 0
                    rows.append([prev_name, path.stem, d, *record, trials, THRESHOLD, SEED, 0.99])
                    if hits is None:
                        print(f"{ratio:>4} | 매칭 {n} | 인라이어 및 N99 추정 불가")
                    else:
                        print(f"{ratio:>4} | 매칭 {n} | 인라이어 {hits} ({percent(rate)})"
                              f" | Best {best}회 | N99 추정 {needed:,}회")
        previous, prev_name = current, path.stem

    save_csv(out / "scores.csv",
             ["frame_a", "frame_b", "detector", "ratio", "matches", "inliers", "inlier_ratio",
              "best_trial", "estimated_trials_99", "status", "trials_run", "threshold_px",
              "seed", "confidence"], rows)
    draw_e2(out / "comparison.png", rows)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    e2()
