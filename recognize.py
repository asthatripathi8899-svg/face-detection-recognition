"""Detect and recognize faces in an image, a video file, or the live webcam.

Examples:
    python recognize.py                         # webcam
    python recognize.py --image group.jpg       # single image
    python recognize.py --video clip.mp4 --save out.mp4

Press Q to quit the live window.
"""
import argparse
import pickle

import cv2
import face_recognition
import numpy as np


def load_known(path):
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except FileNotFoundError:
        raise SystemExit(f"{path} not found. Run encode_faces.py first.")
    return data["names"], data["encodings"]


def annotate(frame, names, encodings, tolerance, scale, model):
    """Detect + recognize every face in `frame` and draw boxes/labels in place."""
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    boxes = face_recognition.face_locations(rgb, model=model)
    faces = face_recognition.face_encodings(rgb, boxes)

    for (top, right, bottom, left), enc in zip(boxes, faces):
        label, color = "Unknown", (0, 0, 255)
        if encodings:
            distances = face_recognition.face_distance(encodings, enc)
            best = int(np.argmin(distances))
            if distances[best] <= tolerance:
                confidence = (1.0 - distances[best]) * 100
                label = f"{names[best]} ({confidence:.0f}%)"
                color = (0, 200, 0)

        # scale coordinates back to the original frame size
        top, right, bottom, left = [int(v / scale) for v in (top, right, bottom, left)]
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)
        cv2.putText(frame, label, (left + 6, bottom - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.putText(frame, f"Faces: {len(boxes)}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encodings", default="encodings.pickle")
    parser.add_argument("--image", help="Path to an image")
    parser.add_argument("--video", help="Path to a video file")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--save", help="Output path for annotated image/video")
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="Lower = stricter matching (0.4-0.6 typical)")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="Resize factor before detection (smaller = faster)")
    parser.add_argument("--model", default="hog", choices=["hog", "cnn"])
    args = parser.parse_args()

    names, encodings = load_known(args.encodings)
    print(f"Loaded {len(encodings)} known encoding(s): {sorted(set(names))}")

    # ---- single image ----
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Cannot read image {args.image}")
        frame = annotate(frame, names, encodings, args.tolerance, args.scale, args.model)
        if args.save:
            cv2.imwrite(args.save, frame)
            print(f"Saved {args.save}")
        cv2.imshow("Recognition", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # ---- video file or webcam ----
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open video source.")

    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = annotate(frame, names, encodings, args.tolerance, args.scale, args.model)

        if args.save and writer is None:
            h, w = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS) or 20
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if writer:
            writer.write(frame)

        cv2.imshow("Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
