import argparse
import time
from pathlib import Path

import cv2
import mss
import numpy as np
import onnxruntime as ort

from labels import LABELS, MEAN, STD

MODELS_DIR = Path(__file__).parent / "models"
ONNX_PATH = MODELS_DIR / "fashion_cnn.onnx"


def softmax(x):
    """Compute softmax values for logits."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def preprocess(frame: np.ndarray) -> np.ndarray:
    """
    Preprocess a BGR frame for Fashion-MNIST inference.
    - Convert to grayscale
    - Resize to 28x28
    - Normalize to [0,1] then apply (x - MEAN) / STD
    - Return as (1, 1, 28, 28) float32 array
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - MEAN) / STD
    return normalized.reshape(1, 1, 28, 28)


def main():
    parser = argparse.ArgumentParser(
        description="Screen capture Fashion-MNIST classifier"
    )
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index (1=primary)")
    parser.add_argument("--left", type=int, default=0, help="Left offset of capture region")
    parser.add_argument("--top", type=int, default=0, help="Top offset of capture region")
    parser.add_argument("--width", type=int, default=0, help="Width of capture (0=full monitor)")
    parser.add_argument("--height", type=int, default=0, help="Height of capture (0=full monitor)")
    parser.add_argument("--fps", type=int, default=15, help="Target frames per second")
    args = parser.parse_args()

    # Load ONNX model
    if not ONNX_PATH.exists():
        print(f"ERROR: ONNX model not found at {ONNX_PATH}")
        print("Please run 'python train_export.py' first to train and export the model.")
        return

    print(f"Loading ONNX model from {ONNX_PATH}...")
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    print("\n" + "=" * 70)
    print("SCREEN CAPTURE FASHION CLASSIFIER")
    print("=" * 70)
    print("Open a clothing photo on screen and crop the capture region tightly")
    print("around the item for better accuracy.")
    print("Press 'q' to quit.")
    print("=" * 70 + "\n")

    frame_delay = 1.0 / args.fps

    with mss.mss() as sct:
        # Get monitor info
        monitor_info = sct.monitors[args.monitor]
        
        # Build capture region
        region = {
            "left": monitor_info["left"] + args.left,
            "top": monitor_info["top"] + args.top,
            "width": args.width if args.width > 0 else monitor_info["width"] - args.left,
            "height": args.height if args.height > 0 else monitor_info["height"] - args.top,
        }

        print(f"Capturing region: {region}")
        print(f"Target FPS: {args.fps}")

        while True:
            start_time = time.time()

            # Capture screen region
            screenshot = sct.grab(region)
            frame = np.array(screenshot)
            # mss returns BGRA, convert to BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # Preprocess and run inference
            input_tensor = preprocess(frame)
            logits = session.run(None, {input_name: input_tensor})[0][0]
            probs = softmax(logits)
            top_idx = int(np.argmax(probs))
            confidence = probs[top_idx]
            label = LABELS[top_idx]

            # Draw overlay
            display_frame = frame.copy()
            text = f"{label} ({confidence:.1%})"
            
            # Background rectangle for text
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(display_frame, (10, 10), (20 + text_w, 40 + text_h), (0, 0, 0), -1)
            cv2.putText(
                display_frame,
                text,
                (15, 35 + text_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Show window
            cv2.imshow("Fashion Classifier (press 'q' to quit)", display_frame)

            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            # Frame rate limiting
            elapsed = time.time() - start_time
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)

    cv2.destroyAllWindows()
    print("Exited.")


if __name__ == "__main__":
    main()
