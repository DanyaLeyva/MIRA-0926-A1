import cv2

video = "datasets/sports/pipelines/p10/subject_10_jump_3_origin.mp4"

cap = cv2.VideoCapture(video)

fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

index = 0

while True:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.resize(frame, (1280, 720))

    cv2.putText(
        frame,
        f"Frame: {index} | Time: {index / fps:.3f} s",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Sports Frame Inspection", frame)

    key = cv2.waitKey(0) & 0xFF

    if key == ord("d"):
        index = min(index + 1, total - 1)
    elif key == ord("a"):
        index = max(index - 1, 0)
    elif key == ord("w"):
        index = min(index + 10, total - 1)
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
