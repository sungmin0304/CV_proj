import argparse
from importlib import import_module

TASKS = ("e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9")


def module(task):
    name = "e1" if task in ("e1a", "e1b") else task
    return import_module(f"experiment.{name}")


def check():
    from .common import FRAMES, ROOT, frame_list, load_checkpoints
    for task in TASKS:
        getattr(module(task), task)
    print("실험 모듈 9개 로드 완료")
    errors = []
    for name, checkpoint in [(FRAMES, "checkpoints_set1.json"), (ROOT / "set2_frames", "checkpoints_set2.json")]:
        try:
            data = frame_list(name)
            load_checkpoints(data, checkpoint)
            print(f"{name.name} {len(data)}장 | {checkpoint} 형식 확인")
        except (SystemExit, OSError, ValueError) as exc:
            errors.append(str(exc))
    try:
        module("e7").interval_inputs()
    except (SystemExit, OSError, ValueError) as exc:
        errors.append(str(exc))
    if errors:
        raise SystemExit("\n".join(errors))
    print("입력 확인 완료. 좌표가 같은 물체를 가리키는지는 직접 확인하세요.")


def main():
    parser = argparse.ArgumentParser(description='실험 선택기. 예시 명령은 py -3.11 -m experiment.experiments --e3')
    group = parser.add_mutually_exclusive_group(required=True)
    for task in (*TASKS, "check"):
        group.add_argument("--" + task, dest="task", action="store_const", const=task)
    task = parser.parse_args().task
    if task == "check":
        check()
    else:
        getattr(module(task), task)()


if __name__ == "__main__":
    main()