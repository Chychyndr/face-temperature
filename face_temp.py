import argparse
import os
import random
import time

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Face temperature demo. Detects faces and draws approximate temperature."
    )

    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video path. Default: 0"
    )

    parser.add_argument(
        "--mode",
        choices=["indoor", "outdoor", "neutral"],
        default="indoor",
        help="Temperature simulation mode."
    )

    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror camera image."
    )

    return parser.parse_args()


def get_video_source(source: str):
    if source.isdigit():
        return int(source)
    return source


class StableTemperature:
    def __init__(self, mode: str):
        self.mode = mode
        self.temperature = self._get_start_temperature()
        self.last_change_time = time.time()
        self.next_change_delay = random.uniform(3.0, 6.0)

    def _get_start_temperature(self) -> float:
        if self.mode == "indoor":
            return random.uniform(36.5, 36.8)

        if self.mode == "outdoor":
            return random.uniform(35.2, 35.8)

        return random.uniform(36.4, 36.7)

    def _get_limits(self):
        if self.mode == "indoor":
            return 36.4, 36.9

        if self.mode == "outdoor":
            return 35.0, 36.0

        return 36.3, 36.8

    def update(self) -> float:
        now = time.time()

        if now - self.last_change_time < self.next_change_delay:
            return self.temperature

        change = random.choice([-0.2, -0.1, 0.1, 0.2])
        min_temp, max_temp = self._get_limits()

        self.temperature += change
        self.temperature = max(min_temp, min(max_temp, self.temperature))

        self.last_change_time = now
        self.next_change_delay = random.uniform(3.0, 6.0)

        return self.temperature


def draw_face_temperature(frame, x, y, w, h, temperature):
    color = (0, 255, 0)

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{temperature:.1f} C"

    label_x = x
    label_y = max(30, y - 10)

    cv2.rectangle(
        frame,
        (label_x, label_y - 28),
        (label_x + 120, label_y + 5),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        label,
        (label_x + 8, label_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA
    )


def main():
    args = parse_args()

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(cascade_path)

    if face_detector.empty():
        raise RuntimeError("Could not load OpenCV face detector.")

    source = get_video_source(args.source)

    if os.name == "nt" and isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera or video source.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    temp_generator = StableTemperature(args.mode)

    print("Started.")
    print("Press Q to quit.")
    print(f"Mode: {args.mode}")
    print("This is only a demo. A normal webcam cannot measure real temperature.")

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(80, 80)
        )

        temperature = temp_generator.update()

        for (x, y, w, h) in faces:
            draw_face_temperature(frame, x, y, w, h, temperature)

        cv2.imshow("Face temperature demo", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()