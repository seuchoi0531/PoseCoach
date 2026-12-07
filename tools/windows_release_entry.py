"""Entry point for the console-free Windows distribution."""

import json
import os
from pathlib import Path
import sys
import traceback


def self_test():
    import tkinter as tk

    import cv2
    import mediapipe as mp
    import numpy as np
    import torch

    from model.graph import NUM_BONES, NUM_JOINTS
    from prototype.classifier import OptionalClassifier
    from prototype.live_app import App
    from prototype.runtime import ROOT, OUTPUT_ROOT

    root = tk.Tk()
    try:
        root.withdraw()
        App(root)
        root.update_idletasks()
        title = root.title()
    finally:
        root.destroy()

    with mp.solutions.pose.Pose() as pose:
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        pose.process(frame)

    classifier = OptionalClassifier()
    with torch.inference_mode():
        joint = torch.zeros((1, 3, 60, NUM_JOINTS))
        bone = torch.zeros((1, 3, 60, NUM_BONES))
        scores = classifier.model(joint, bone)["score"]
    if tuple(scores.shape) != (1, len(classifier.names)) or not bool(torch.isfinite(scores).all()):
        raise RuntimeError("The bundled classifier returned unexpected scores.")

    audio = {}
    try:
        import pyttsx3

        engine = pyttsx3.init()
        audio["voice_count"] = len(engine.getProperty("voices") or [])
        engine.stop()
    except Exception as exc:
        audio["error"] = f"{type(exc).__name__}: {exc}"

    return {
        "ok": True,
        "frozen": getattr(sys, "frozen", False),
        "app_title": title,
        "checkpoint": str(ROOT / "checkpoints" / "best_model.pt"),
        "output_folder": str(OUTPUT_ROOT),
        "labels": classifier.names,
        "opencv": cv2.__version__,
        "mediapipe": mp.__version__,
        "torch": torch.__version__,
        "audio": audio,
    }


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        report_path = Path(sys.argv[2])
        try:
            report = self_test()
        except Exception:
            report = {"ok": False, "traceback": traceback.format_exc()}
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0 if report["ok"] else 1

    from prototype.live_app import main as run_app

    run_app()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
