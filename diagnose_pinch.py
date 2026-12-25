"""Record numeric pinch ratios without moving the mouse or saving images."""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

from app import CameraError, DEFAULT_CONFIG, DEFAULT_MODEL, ROOT, cv2, limit_frame_width, open_camera
from gesture_mouse.config import load_settings
from gesture_mouse.gesture import extract_features
from gesture_mouse.overlay import render_preview
from gesture_mouse.tracker import HandTracker, ModelError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="捏合比例诊断：只记录数值，不移动/点击鼠标")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--duration", type=float, default=20.0, help="记录秒数，默认 20")
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "pinch_diagnosis.txt")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.duration <= 0:
        print("--duration 必须大于 0", file=sys.stderr)
        return 2
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        settings = load_settings(args.config)
        if args.camera is not None:
            settings = dataclasses.replace(settings, camera_index=args.camera)
    except Exception as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2

    tracker = None
    capture = None
    window_name = "MediaPipe Pinch Diagnosis (no mouse actions)"
    try:
        tracker = HandTracker(args.model)
        capture = open_camera(
            settings.camera_index,
            settings.camera_width,
            settings.camera_height,
            settings.camera_fps,
            settings.camera_fourcc,
        )
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window_name, settings.camera_width, settings.camera_height)
        print(f"捏合诊断中：请做 3 次自然捏合（拇指食指相碰，保持约半秒后松开），持续 {args.duration:g} 秒。")
        print("只记录捏合比例等数值，不保存画面，不会移动光标或点击。按 q 或 Esc 可提前结束。")
        minimum_3d = float("inf")
        minimum_2d = float("inf")
        samples = 0
        hand_frames = 0
        started = time.monotonic()
        with output.open("w", encoding="utf-8", newline="\n") as log:
            log.write("# gesture mouse pinch diagnosis\n")
            log.write(
                f"# pinch_on={settings.pinch_on} pinch_off={settings.pinch_off} "
                f"pinch_2d_on={settings.pinch_2d_on} pinch_2d_off={settings.pinch_2d_off} "
                f"pinch_2d_release_delta={settings.pinch_2d_release_delta}\n"
            )
            log.write(
                "# elapsed_s\tpinch_ratio_3d\tpinch_ratio_2d\tfingers_thumb_to_pinky\tpalm_x\tpalm_y\n"
            )
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise CameraError("读取摄像头画面失败。请检查摄像头是否被其他程序占用。")
                frame = limit_frame_width(frame, settings.camera_width)
                if settings.mirror:
                    frame = cv2.flip(frame, 1)
                elapsed = time.monotonic() - started
                observations = tracker.detect(frame, int(elapsed * 1000))
                observation = observations[0] if observations else None
                features = extract_features(observation) if observation is not None else None
                samples += 1
                if features is not None:
                    hand_frames += 1
                    minimum_3d = min(minimum_3d, features.pinch_ratio)
                    minimum_2d = min(minimum_2d, features.pinch_ratio_2d)
                    flags = "".join("1" if value else "0" for value in features.fingers)
                    log.write(
                        f"{elapsed:.4f}\t{features.pinch_ratio:.5f}\t{features.pinch_ratio_2d:.5f}\t{flags}\t"
                        f"{features.palm[0]:.4f}\t{features.palm[1]:.4f}\n"
                    )
                else:
                    log.write(f"{elapsed:.4f}\tNA\tNA\tNA\tNA\tNA\n")
                log.flush()

                canvas = render_preview(
                    frame,
                    observation,
                    features,
                    "move" if features is not None else "no_hand",
                    settings,
                    fps=None,
                )
                height, width = canvas.shape[:2]
                cv2.rectangle(canvas, (0, 76), (width, 112), (22, 26, 34), -1)
                value_3d = f"{features.pinch_ratio:.3f}" if features is not None else "--"
                value_2d = f"{features.pinch_ratio_2d:.3f}" if features is not None else "--"
                minimum_3d_text = f"{minimum_3d:.3f}" if minimum_3d != float("inf") else "--"
                minimum_2d_text = f"{minimum_2d:.3f}" if minimum_2d != float("inf") else "--"
                text = (
                    f"3D {value_3d} <= {settings.pinch_on:.2f} | "
                    f"2D {value_2d} <= {settings.pinch_2d_on:.2f} | "
                    f"MIN {minimum_3d_text} / {minimum_2d_text}"
                )
                cv2.putText(canvas, text, (16, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 235, 155), 1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    "Pinch 3 times: touch thumb + index, hold 0.5s, release",
                    (16, 134),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    break
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                if elapsed >= args.duration:
                    break
            log.write(
                f"# summary samples={samples} hand_frames={hand_frames} "
                f"min_ratio_3d={minimum_3d if minimum_3d != float('inf') else 'NA'} "
                f"min_ratio_2d={minimum_2d if minimum_2d != float('inf') else 'NA'}\n"
            )
        print(
            f"诊断结束：{samples} 帧，其中 {hand_frames} 帧检测到手，"
            f"最低三维比例 {minimum_3d:.4f}，最低二维比例 {minimum_2d:.4f}。"
            if hand_frames else "诊断结束：没有检测到手。"
        )
        print(f"结果已写入 {output}")
        return 0
    except (ModelError, CameraError, OSError, RuntimeError) as exc:
        print(f"诊断失败: {exc}", file=sys.stderr)
        return 1
    finally:
        if tracker is not None:
            tracker.close()
        if capture is not None:
            capture.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
