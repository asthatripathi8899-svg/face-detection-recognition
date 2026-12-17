"""Register a new person: capture face images from the webcam.

Usage:
    python register_face.py --name Aaradhya --count 15

Controls:  SPACE = save current frame (exactly one face must be visible)
           Q     = quit
Tip: vary head angle, distance and lighting between shots.
"""
import argparse
import os

import cv2


def main():
    parser = argparse.ArgumentParser(description="Capture and register a new face")
    parser.add_argument("--name", required=True, help="Person's name")
    parser.add_argument("--count", type=int, default=15, help="Images to capture")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    args = parser.parse_args()

    out_dir = os.path.join("known_faces", args.name)
    os.makedirs(out_dir, exist_ok=True)
    start_idx = len([f for f in os.listdir(out_dir)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    # Haar cascade is used only as a live guide so we know a face is in view
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    saved = 0
    print(f"Registering '{args.name}'. Press SPACE to capture, Q to quit.")
    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        display = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(display, f"{args.name}: {saved}/{args.count}  (SPACE=save, Q=quit)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Register Face", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            if len(faces) != 1:
                print("Need exactly one face in view. Try again.")
                continue
            path = os.path.join(out_dir, f"{start_idx + saved + 1}.jpg")
            cv2.imwrite(path, frame)
            saved += 1
            print(f"Saved {path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {saved} image(s) saved. Now run: python encode_faces.py")


if __name__ == "__main__":
    main()
