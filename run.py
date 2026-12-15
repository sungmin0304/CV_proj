import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from harris import detect_harris

ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "set1_frames"
OUT = ROOT / "results" / "original_frames"


def read_photo(path):
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    photo = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"사진을 읽지 못했습니다. {path}")
    return photo


def run_step1(frames):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "src_frame", "width", "height", "harris_count"])

        for frame in frames:
            path = FRAMES / frame["file"]
            photo = read_photo(path)
            gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
            xy, scores = detect_harris(gray)

            points = np.column_stack((xy, scores))
            np.savetxt(OUT / f"{path.stem}_points.csv", points, delimiter=",",
                       header="x,y,R", comments="", fmt=("%d", "%d", "%.12g"))

            height, width = gray.shape
            writer.writerow([path.name, frame["src_frame"], width, height, len(xy)])
            print(f"{path.name} | Harris 검출점 {len(xy)}개")


def visualize(frames):
    for frame in frames:
        path = FRAMES / frame["file"]
        points_file = OUT / f"{path.stem}_points.csv"
        if not points_file.exists():
            raise SystemExit("검출 결과가 없습니다. 먼저 python run.py --step1 을 실행하세요.")

        photo = read_photo(path)
        with points_file.open(encoding="utf-8", newline="") as file:
            for point in csv.DictReader(file):
                center = (int(point["x"]), int(point["y"]))
                cv2.circle(photo, center, 4, (25, 18, 10), 3, cv2.LINE_AA)
                cv2.circle(photo, center, 4, (20, 240, 255), 1, cv2.LINE_AA)

        ok, data = cv2.imencode(".png", photo)
        if not ok:
            raise OSError(f"그림을 만들지 못했습니다. {path.name}")
        data_path = OUT / f"{path.stem}_harris.png"
        data_path.write_bytes(data.tobytes())
        print(f"저장 완료 | {data_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set 1 Harris 검출 및 시각화")
    parser.add_argument("--step1", action="store_true", help="Harris 검출 후 CSV 저장")
    parser.add_argument("--visualize", action="store_true", help="저장된 좌표로 PNG 만들기")
    args = parser.parse_args()
    if not (args.step1 or args.visualize):
        parser.error("--step1 또는 --visualize 옵션을 지정하세요.")
    frames = json.loads((FRAMES / "summary.json").read_text(encoding="utf-8"))["saved"]
    if args.step1:
        run_step1(frames)
    if args.visualize:
        visualize(frames)