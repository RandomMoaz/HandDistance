import cv2
import mathq
import mediapipe as mp
import numpy as np


mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mpdraw = mp.solutions.drawing_utils



def calculate_distance(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


# Finger Counting

def count_fingers(lmList, handType):
    fingers = []

    
    cam_corrected = "Right" if handType == "Left" else "Left"

    if cam_corrected == "Right":
        fingers.append(1 if lmList[4][1] > lmList[3][1] else 0)
    else:
        fingers.append(1 if lmList[4][1] < lmList[3][1] else 0)

    fingerTips = [8, 12, 16, 20]
    fingerPips = [6, 10, 14, 18]

    # Other fingers
    for tip, pip in zip(fingerTips, fingerPips):
        fingers.append(1 if lmList[tip][2] < lmList[pip][2] else 0)

    return fingers



# OK Gesture
def detect_OK(lmList, boxW):
    thumb = lmList[4]
    index = lmList[8]
    dist = calculate_distance(thumb[1], thumb[2], index[1], index[2])

    threshold = boxW * 0.18    
    return dist < threshold



# Fist Gesture
def detect_fist(fingers):
    return sum(fingers) <= 1



# Regression for Distance
x = [300, 245, 200, 170, 145, 130, 112, 103, 93, 87, 80, 75, 70, 67, 62, 59, 57]
y = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
coff = np.polyfit(x, y, 2)


# Camera

cap = cv2.VideoCapture(0)
cap.set(3, 1300)
cap.set(4, 800)

smooth_dist = 0

while True:
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)
    h, w, c = frame.shape

    if results.multi_hand_landmarks:
        for handTypeObj, handLms in zip(results.multi_handedness, results.multi_hand_landmarks):

            lmList = []
            xList = []
            yList = []

            for id, lm in enumerate(handLms.landmark):
                px, py = int(lm.x * w), int(lm.y * h)
                lmList.append([id, px, py])
                xList.append(px)
                yList.append(py)

            mpdraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)

            # Bounding box
            xmin, xmax = min(xList), max(xList)
            ymin, ymax = min(yList), max(yList)

            pad = 10
            xmin = max(0, xmin - pad)
            ymin = max(0, ymin - pad)
            xmax = min(w, xmax + pad)
            ymax = min(h, ymax + pad)

            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (255, 0, 255), 2)

            boxW = xmax - xmin

            handType = handTypeObj.classification[0].label
            cv2.putText(frame, handType, (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

            # -------- Finger Counting --------
            fingers = count_fingers(lmList, handType)
            total_fingers = sum(fingers)

            cv2.putText(frame, f"Fingers: {total_fingers}", (xmin, ymin - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # -------- Fist --------
            if detect_fist(fingers):
                cv2.putText(frame, "FIST", (xmin, ymax + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # -------- OK Gesture --------
            if detect_OK(lmList, boxW):
                cv2.putText(frame, "OK", (xmin, ymax + 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # -------- Distance Calculation --------
            try:
                x1, y1 = lmList[5][1], lmList[5][2]
                x2, y2 = lmList[17][1], lmList[17][2]

                dist_px = calculate_distance(x1, y1, x2, y2)
                A, B, C = coff
                dist_cm = A * dist_px**2 + B * dist_px + C

                smooth_dist = 0.8 * smooth_dist + 0.2 * dist_cm

                cv2.putText(frame, f"{int(smooth_dist)} cm", (xmin, ymax + 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            except:
                pass

    cv2.imshow("Hand Tracking + Gestures", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
