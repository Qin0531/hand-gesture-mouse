"""Headless benchmark of the gesture pipeline (no camera or desktop windows)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gesture_mouse.config import load_settings
from gesture_mouse.filters import OneEuroFilter
from gesture_mouse.gesture import GestureEngine, extract_features
from gesture_mouse.overlay import render_preview
from gesture_mouse.pointer import RelativePointer
from gesture_mouse.tracker import HandTracker

STAGES = ("mirror", "detect", "features", "gesture", "smooth_pointer", "preview", "total")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(len(ordered) * fraction) - 1))
    return ordered[index]


def run_benchmark(iterations: int, warmup: int) -> dict:
    settings = load_settings(ROOT / "config.json")
    sample = ROOT / "tests" / "assets" / "woman_hands.jpg"
    original = cv2.imread(str(sample))
    if original is None:
        raise RuntimeError(f"无法读取示例图: {sample}")
    base_frame = cv2.resize(original, (settings.camera_width, settings.camera_height), interpolation=cv2.INTER_AREA)
    frame = cv2.flip(base_frame, 1) if settings.mirror else base_frame
    tracker = HandTracker(ROOT / "models" / "hand_landmarker.task")
    samples: dict[str, list[float]] = {name: [] for name in STAGES}
    try:
        warmup_started = time.perf_counter()
        index = 0
        while index < warmup or time.perf_counter() - warmup_started < 1.5:
            tracker.detect(frame, index * 16)
            index += 1
        engine = GestureEngine(settings)
        smoother_x = OneEuroFilter(settings.min_cutoff, settings.beta, settings.d_cutoff)
        smoother_y = OneEuroFilter(settings.min_cutoff, settings.beta, settings.d_cutoff)
        pointer = RelativePointer(1920, 1080, settings.sensitivity, (960, 540))
        started = time.perf_counter()
        for index in range(iterations):
            loop_start = time.perf_counter()
            mark = loop_start
            display_frame = cv2.flip(base_frame, 1) if settings.mirror else base_frame
            samples["mirror"].append((time.perf_counter() - mark) * 1000)
            mark = time.perf_counter()
            observations = tracker.detect(display_frame, 10_000 + index * 16)
            samples["detect"].append((time.perf_counter() - mark) * 1000)
            observation = observations[0] if observations else None
            mark = time.perf_counter()
            features = extract_features(observation) if observation is not None else None
            samples["features"].append((time.perf_counter() - mark) * 1000)
            now = time.perf_counter()
            mark = time.perf_counter()
            output = engine.update(features, now)
            samples["gesture"].append((time.perf_counter() - mark) * 1000)
            mark = time.perf_counter()
            if output.cursor is not None:
                sx = smoother_x.filter(output.cursor[0], now)
                sy = smoother_y.filter(output.cursor[1], now)
                pointer.apply((sx, sy))
            else:
                pointer.reset_anchor()
                smoother_x.reset()
                smoother_y.reset()
            samples["smooth_pointer"].append((time.perf_counter() - mark) * 1000)
            mark = time.perf_counter()
            render_preview(
                display_frame,
                observation,
                features,
                output.status,
                settings,
                cursor_position=pointer.position,
                fps=1.0 / max(now - started, 1e-3),
            )
            samples["preview"].append((time.perf_counter() - mark) * 1000)
            samples["total"].append((time.perf_counter() - loop_start) * 1000)
    finally:
        tracker.close()
    summary = {}
    for name, values in samples.items():
        median = statistics.median(values)
        summary[name] = {
            "mean_ms": round(statistics.mean(values), 3),
            "median_ms": round(median, 3),
            "p95_ms": round(percentile(values, 0.95), 3),
            "max_ms": round(max(values), 3),
        }
    summary["total"]["median_fps"] = round(1000.0 / summary["total"]["median_ms"], 1)
    summary["meta"] = {
        "iterations": iterations,
        "warmup": warmup,
        "resolution": [settings.camera_width, settings.camera_height],
        "note": "Headless compute only; excludes webcam read, cv2.imshow, and Windows message loop.",
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="手势鼠标热路径基准（无摄像头/无窗口）")
    parser.add_argument("--iterations", type=int, default=180)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations 必须大于 0，warmup 不能为负数")
    summary = run_benchmark(args.iterations, args.warmup)
    print(f"{'stage':15s} {'mean':>9s} {'median':>9s} {'p95':>9s} {'max':>9s}")
    for name in STAGES:
        row = summary[name]
        print(
            f"{name:15s} {row['mean_ms']:8.2f}ms {row['median_ms']:8.2f}ms "
            f"{row['p95_ms']:8.2f}ms {row['max_ms']:8.2f}ms"
        )
    print(f"median pipeline: {summary['total']['median_ms']:.2f} ms "
          f"({summary['total']['median_fps']:.1f} fps compute headroom)")
    if args.json:
        args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
