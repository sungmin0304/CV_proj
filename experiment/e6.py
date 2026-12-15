import numpy as np
from blending import BANDS, TILE_W, alpha_line, blend, comparison_row
from run import FRAMES, read_photo
from warping import save_png

from .common import (
    BLUE,
    ITERATIONS,
    MUTED,
    RATIO,
    RED,
    SEED,
    THRESHOLD,
    figure,
    frame_list,
    label,
    layout,
    output_dir,
    save_csv,
    set1_geometry,
    warp_all,
)


def mixed_pixels(spans, band):
    lengths, freqs = np.unique(spans[:, 2] - spans[:, 1] + 1, return_counts=True)
    n = 0
    for length, count in zip(lengths, freqs):
        a = alpha_line(int(length), band)
        n += int(count) * int(np.count_nonzero((a > 0) & (a < 1)))
    return n


def e6():
    frames, out = frame_list(), output_dir("e6")
    photos = [read_photo(FRAMES / f["file"]) for f in frames]
    ref = len(frames) // 2
    width = 128 + (TILE_W + 6) * (len(frames) - 1)
    img = figure("E6   /   Blending width", "Set 1    /    Same crops at each width    /    Gap in RGB levels",
                 1512, 2 * width + 82)
    rows = []
    for j, (detector, pairs) in enumerate(set1_geometry(frames).items()):
        x = 28 + j * (width + 26)
        label(img, x, 126, detector, 0.84, BLUE)
        try:
            H, size, _ = layout(frames, pairs, ref)
            warped, masks = warp_all(photos, H, size)
        except (ValueError, np.linalg.LinAlgError) as exc:
            label(img, x, 210, "No valid panorama", 0.74, RED)
            rows.append([detector, None, None, None, None, None, None, None, ref, RATIO, ITERATIONS, THRESHOLD, SEED, str(exc)])
            print(f"{detector} | {exc}")
            continue
        for idx, choice in enumerate(BANDS):
            band = choice if choice == "full" else int(choice)
            panorama, _, joins = blend(warped, masks, band)
            save_png(out / f"{detector.lower()}_{choice}.png", panorama)
            records = []
            crops = comparison_row(panorama, joins, band, detector, records)
            y = 148 + idx * 255
            if not joins:
                label(img, x, y + 76, f"{choice}   /   No overlap", 0.73, RED)
                rows.append([detector, choice, None, None, 0, 0, None, 0, ref, RATIO, ITERATIONS, THRESHOLD, SEED, "no_overlap"])
                continue
            img[y + 33:y + 33 + crops.shape[0], x:x + crops.shape[1]] = crops
            for k, (record, (_, spans)) in enumerate(zip(records, joins)):
                mixed = mixed_pixels(spans, band)
                rows.append([*record, mixed, ref, RATIO, ITERATIONS, THRESHOLD, SEED, "ok"])
                gap = record[-1]
                value = f"{gap:.2f}" if gap != "" else "N/A"
                label(img, x + 128 + k * (TILE_W + 6), y + 23, f"Seam {k + 1}    /    Gap {value}", 0.62)
            print(f"{detector} | 폭 {choice} | 경계 {len(joins)}개")
        del warped, masks
    label(img, 28, 1451, "Gap = mean absolute channel difference across the seam center. Real edges can also increase the gap.", 0.66, MUTED, 2 * width)
    label(img, 28, 1491, "Inspect the same rails, poles and ground markings for doubled contours. Wider bands can soften a seam while increasing ghosting.", 0.64, MUTED, 2 * width)
    save_csv(out / "scores.csv", ["detector", "band_px", "join", "added_frame_index", "overlap_px",
             "sample_pairs", "mean_center_absdiff", "mixed_px", "reference_index", "ratio",
             "iterations", "threshold_px", "seed", "status"], rows)
    save_png(out / "comparison.png", img)
    print(f"저장 위치 | {out}")


if __name__ == "__main__":
    e6()
