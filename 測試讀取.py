import cv2

v = "Coffee_room_01/Coffee_room_01/Videos/video (1).avi"
for name, api in [("MSMF", cv2.CAP_MSMF), ("FFMPEG", cv2.CAP_FFMPEG)]:
    print("測試", name, flush=True)
    cap = cv2.VideoCapture(v, api)
    ok, f = cap.read()
    print(name, "結果：", ok, None if f is None else f.shape, flush=True)
    cap.release()