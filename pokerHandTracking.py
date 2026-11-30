
import cvzone
from ultralytics import YOLO
import cv2
import math
from poker_hand_function import findPokerHand


cup = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cup.set(3, 640)
cup.set(4, 480)


model = YOLO('best (1).pt')

classNames = ['10C', '10D', '10H', '10S',
              '2C', '2D', '2H', '2S',
              '3C', '3D', '3H', '3S',
              '4C', '4D', '4H', '4S',
              '5C', '5D', '5H', '5S',
              '6C', '6D', '6H', '6S',
              '7C', '7D', '7H', '7S',
              '8C', '8D', '8H', '8S',
              '9C', '9D', '9H', '9S',
              'AC', 'AD', 'AH', 'AS',
              'JC', 'JD', 'JH', 'JS',
              'KC', 'KD', 'KH', 'KS',
              'QC', 'QD', 'QH', 'QS']


while True:
    success, img = cup.read()

    if not success:
        break

    result = model(img, stream=True, conf=0.7, verbose=False)
    hand = []

    for r in result:
        for box in r.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            cvzone.cornerRect(img, (x1, y1, w, h))

            conf = math.ceil(float(box.conf[0]) * 100) / 100

            cls = int(box.cls[0])
            currentClass = classNames[cls]

            cvzone.putTextRect(img, f"{currentClass} {conf}",
                               (max(0, x1), max(35, y1)),
                               scale=1, thickness=1)

            if conf > 0.5:
                hand.append(currentClass)

    # Remove duplicate cards
    hand = list(dict.fromkeys(hand))

    # Evaluate only when exactly 5 different cards are detected
    if len(hand) == 5:
        results = findPokerHand(hand)

        cvzone.putTextRect(img, f"Your Hand: {results}",
                           (300, 75), scale=3, thickness=5)

    cv2.imshow("Poker Hand Detector", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cup.release()
cv2.destroyAllWindows()
