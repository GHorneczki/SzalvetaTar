import cv2


CAMERA_INDEX = 1

TEST_RESOLUTIONS = [
    (640, 480),
    (800, 600),
    (1280, 720),
    (1280, 960),
    (1600, 1200),
    (1920, 1080),
    (2048, 1536),
    (2560, 1440),
    (2592, 1944),
    (3264, 2448),
    (3840, 2160),
]


def test_resolution(width: int, height: int) -> tuple[int, int, bool]:
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not cap.isOpened():
        return 0, 0, False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    ok, frame = cap.read()

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    return actual_width, actual_height, ok and frame is not None


def main() -> None:
    print(f"Kamera index: {CAMERA_INDEX}")
    print("-" * 65)

    for requested_width, requested_height in TEST_RESOLUTIONS:
        actual_width, actual_height, success = test_resolution(
            requested_width,
            requested_height,
        )

        status = "OK" if success else "HIBA"

        print(
            f"Kért: {requested_width:4} x {requested_height:4}  "
            f"-> Kapott: {actual_width:4} x {actual_height:4}  "
            f"[{status}]"
        )


if __name__ == "__main__":
    main()