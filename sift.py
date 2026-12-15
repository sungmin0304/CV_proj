import numpy as np
from harris import gaussian  

def gaussian_octave(base, sigma0, intervals):
    sigmas = sigma0 * 2 ** (np.arange(intervals + 3) / intervals)
    images = [base]
    for i in range(1, len(sigmas)):
       
        extra = np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2)
        images.append(gaussian(images[-1], extra))
    return images, sigmas


def find_extrema(dogs, level, contrast):
    h, w = dogs[level].shape
    center = dogs[level][1:-1, 1:-1]
    strong = np.abs(center) > contrast
    is_max = strong.copy()
    is_min = strong.copy()

    for ds in (-1, 0, 1):
        layer = dogs[level + ds]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if ds == dy == dx == 0:
                    continue
                neighbor = layer[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
                is_max &= center > neighbor
                is_min &= center < neighbor

    y, x = np.nonzero(is_max | is_min)
    return x + 1, y + 1


def detect_sift(gray, octaves=3, intervals=3, sigma0=1.6, contrast=0.015):
    base = gaussian(gray, sigma0)
    points = []
    for octave in range(octaves):
        if min(base.shape) < 3:
            break
        images, sigmas = gaussian_octave(base, sigma0, intervals)
        dogs = [images[i + 1] - images[i] for i in range(len(images) - 1)]

        factor = 2 ** octave
        for level in range(1, len(dogs) - 1):
            x, y = find_extrema(dogs, level, contrast)
            sigma = sigmas[level] * factor
            points.append(np.column_stack((
                x * factor, y * factor, np.full(len(x), sigma),
                np.full(len(x), octave), np.full(len(x), level), dogs[level][y, x]
            )))

        base = images[intervals][::2, ::2]

    return np.vstack(points) if points else np.empty((0, 6))


def check_set1(visualize=False):
    import csv
    import json
    import cv2
    from run import ROOT, FRAMES, read_photo

    out = ROOT / "results" / "sift"
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((FRAMES / "summary.json").read_text(encoding="utf-8"))["saved"]
    with (out / "counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "src_frame", "sift_count"])
        for frame in frames:
            path = FRAMES / frame["file"]
            photo = read_photo(path)
            gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
            points = detect_sift(gray)
            np.savetxt(out / f"{path.stem}_points.csv", points, delimiter=",",
                       header="x,y,sigma,octave,level,DoG", comments="",
                       fmt=("%d", "%d", "%.12g", "%d", "%d", "%.12g"))
            writer.writerow([path.name, frame["src_frame"], len(points)])
            print(f"{path.name} | SIFT 검출점 {len(points)}개")

            if visualize:
                for x, y, sigma in points[:, :3]:
                    center = (int(x), int(y))
                    radius = round(1.5 * sigma)
                    cv2.circle(photo, center, radius, (25, 18, 10), 3, cv2.LINE_AA)
                    cv2.circle(photo, center, radius, (20, 240, 255), 1, cv2.LINE_AA)
                ok, data = cv2.imencode(".png", photo)
                if not ok:
                    raise OSError(f"그림을 만들지 못했습니다. {path.name}")
                (out / f"{path.stem}_sift.png").write_bytes(data.tobytes())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Set 1 SIFT 검출기 점검")
    parser.add_argument("--visualize", action="store_true", help="검출 사진도 함께 저장")
    args = parser.parse_args()
    check_set1(args.visualize)
