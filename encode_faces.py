"""Build 128-d face embeddings for everyone in known_faces/.

Folder layout:  known_faces/<person_name>/<image>.jpg
Output:         encodings.pickle
"""
import argparse
import os
import pickle

import face_recognition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="known_faces")
    parser.add_argument("--output", default="encodings.pickle")
    parser.add_argument("--model", default="hog", choices=["hog", "cnn"],
                        help="hog = fast on CPU, cnn = more accurate (needs GPU)")
    args = parser.parse_args()

    names, encodings = [], []
    if not os.path.isdir(args.dataset):
        raise SystemExit(f"Dataset folder '{args.dataset}' not found.")

    for person in sorted(os.listdir(args.dataset)):
        person_dir = os.path.join(args.dataset, person)
        if not os.path.isdir(person_dir):
            continue
        count = 0
        for fname in sorted(os.listdir(person_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image = face_recognition.load_image_file(os.path.join(person_dir, fname))
            boxes = face_recognition.face_locations(image, model=args.model)
            if len(boxes) != 1:
                print(f"  skip {person}/{fname}: found {len(boxes)} faces")
                continue
            enc = face_recognition.face_encodings(image, boxes)[0]
            names.append(person)
            encodings.append(enc)
            count += 1
        print(f"{person}: {count} encoding(s)")

    with open(args.output, "wb") as f:
        pickle.dump({"names": names, "encodings": encodings}, f)
    print(f"Saved {len(names)} encodings to {args.output}")


if __name__ == "__main__":
    main()
