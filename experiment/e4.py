from pathlib import Path

import numpy as np
from homography import dlt, reprojection_errors
from warping import save_png

from .common import (
    BLUE,
    GREEN,
    MUTED,
    RATIO,
    RED,
    SEED,
    base_matches,
    figure,
    frame_list,
    label,
    output_dir,
    save_csv,
)

BUDGETS = (20, 100, 500)
LIMITS = (1, 3, 10)
SEEDS = range(SEED, SEED + 10)


def one_seed(src, dst, seed):
    rng = np.random.default_rng(seed)
    best = {}
    for trial in range(1, max(BUDGETS) + 1):
        if len(src) >= 4:
            ids = rng.choice(len(src), 4, replace=False)
            try:
                H4 = dlt(src[ids], dst[ids], normalize=True)
            except (ValueError, np.linalg.LinAlgError):
                pass
            else:
                errors = reprojection_errors(H4, src, dst)
                for tau in LIMITS:
                    good = errors < tau
                    n = int(good.sum())
                    if n < 4:
                        continue
                    score = (n, -errors[good].mean())
                    if tau not in best or score > best[tau][0]:
                        best[tau] = score, good, trial
        if trial in BUDGETS:
            for tau in LIMITS:
                if tau not in best:
                    yield trial, tau, None, 0, None, 0, "no_model"
                    continue
                (n, _), good, chosen = best[tau]
                try:
                    H = dlt(src[good], dst[good], normalize=True)
                    count = int((reprojection_errors(H, src, dst) < tau).sum())
                    status = "ok" if count >= 4 else "weak_support"
                except (ValueError, np.linalg.LinAlgError):
                    count, status = None, "refit_failed"
                yield trial, tau, chosen, n, count, count if status == "ok" else 0, status


def draw(path, panels):
    height = 164 + ((len(panels) + 1) // 2) * 406
    img = figure("E4   /   RANSAC", "10 seeds per cell    /    Ratio 0.75    /    Normalized DLT", height)
    for k, (title, scores) in enumerate(panels):
        x, y = 32 + (k % 2) * 784, 98 + (k // 2) * 406
        label(img, x, y + 26, title, 0.78)
        img[y + 48:y + 94, x:x + 746] = (245, 240, 234)
        for col, text in enumerate(("Trials", "1 px", "3 px", "10 px")):
            label(img, x + [10, 111, 319, 527][col], y + 79, text)
        highest = max(1, max(s[0] for s in scores.values()))
        for i, budget in enumerate(BUDGETS):
            top = y + 98 + 94 * i
            label(img, x + 10, top + 47, budget, 0.74, MUTED)
            for j, tau in enumerate(LIMITS):
                mean, var, failed = scores[budget, tau]
                left = x + 111 + 208 * j
                color = RED if failed else (GREEN if j == 1 else BLUE)
                img[top + 11:top + 19, left:left + 174] = (238, 235, 230)
                img[top + 11:top + 19, left:left + round(174 * mean / highest)] = color
                label(img, left, top + 46, f"{mean:.1f}" + (f"  ({failed} fail)" if failed else ""), 0.67, color, 196)
                label(img, left, top + 73, f"Var {var:.2f}", 0.58, MUTED, 188)
    label(img, 32, height - 33, "Mean accepted inliers and population variance over 10 runs. Failed runs count as zero. Bars share a scale within each panel.", 0.62, MUTED, 1520)
    save_png(path, img)


def e4():
    frames, out = frame_list(), output_dir("e4")
    trials, summary, panels = [], [], []
    for i, d, src, dst in base_matches(frames):
        a, b = [Path(f["file"]).stem for f in frames[i:i + 2]]
        print(f"{a} -> {b} | {d} | 9조건 x 10회", flush=True)
        groups = {(n, t): [] for n in BUDGETS for t in LIMITS}
        for seed in SEEDS:
            for n, tau, chosen, raw, refit, valid, status in one_seed(src, dst, seed):
                trials.append([a, b, d, RATIO, len(src), n, tau, seed, chosen, raw, refit, valid, status])
                groups[n, tau].append((valid, raw, status))
        scores = {}
        for (n, tau), values in groups.items():
            accepted = [v[0] for v in values]
            raw = [v[1] for v in values]
            ok = [v[0] for v in values if v[2] == "ok"]
            failed = len(values) - len(ok)
            mean, var = np.mean(accepted), np.var(accepted, ddof=0)
            scores[n, tau] = mean, var, failed
            summary.append([a, b, d, RATIO, len(src), n, tau, len(values), failed, mean, var,
                            np.mean(raw), np.var(raw), np.mean(ok) if ok else None,
                            np.var(ok) if ok else None])
        panels.append((f"{a[-3:]} -> {b[-3:]}   /   {d}   /   {len(src)} matches", scores))
    fields = ["frame_a", "frame_b", "detector", "ratio", "matches", "iterations", "threshold_px"]
    save_csv(out / "trials.csv", fields + ["seed", "best_trial", "inliers_4pt", "inliers_refit",
                                     "accepted_inliers", "status"], trials)
    save_csv(out / "scores.csv", fields + ["runs", "failed_runs", "mean_inliers", "variance_inliers",
                                     "mean_4pt", "variance_4pt", "mean_success", "variance_success"], summary)
    draw(out / "comparison.png", panels)
    print(f"총 {len(trials)}회 | 저장 위치 {out}")


if __name__ == "__main__":
    e4()
