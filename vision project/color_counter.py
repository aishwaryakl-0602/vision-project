import cv2
import numpy as np

cap = cv2.VideoCapture(0)

count = 0
object_inside = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    h, w, _ = frame.shape
    x1, y1 = w//3, h//3
    x2, y2 = 2*w//3, 2*h//3

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    lower_red = np.array([0, 120, 70])
    upper_red = np.array([10, 255, 255])
    mask = cv2.inRange(hsv, lower_red, upper_red)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    detected = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            cx = x + w_box // 2
            cy = y + h_box // 2

            cv2.rectangle(frame, (x, y), (x+w_box, y+h_box), (0, 255, 0), 2)

            if x1 < cx < x2 and y1 < cy < y2:
                detected = True

    if detected and not object_inside:
        object_inside = True
    elif not detected and object_inside:
        count += 1
        object_inside = False

    cv2.putText(frame, f"Objects Counted: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Color Detection Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()