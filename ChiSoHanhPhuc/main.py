import cv2
from fer import FER
import pandas as pd
from datetime import datetime

cap = cv2.VideoCapture(0)
detector = FER(mtcnn=True)

emotion_log = pd.DataFrame(columns=["timestamp", "emotion", "score", "happiness_index"])

def calculate_happiness_index(emotion, score):
    if emotion == 'happy':
        return score * 100
    elif emotion == 'neutral':
        return score * 50
    elif emotion in ['sad', 'angry', 'disgust', 'fear']:
        return score * 10
    else:
        return 0

print("Nhấn Q để thoát chương trình nhận diện.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = detector.detect_emotions(frame)
    for result in results:
        (x, y, w, h) = result["box"]
        emotion, score = max(result["emotions"].items(), key=lambda item: item[1])
        happiness_index = calculate_happiness_index(emotion, score)
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        emotion_log.loc[len(emotion_log)] = [timestamp, emotion, score, happiness_index]

        # Vẽ
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f'{emotion} ({score:.2f})', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        cv2.putText(frame, f'Happiness: {happiness_index:.0f}', (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Real-Time Emotion Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Ghi file
cap.release()
cv2.destroyAllWindows()
emotion_log.to_csv("happiness_log.csv", index=False)
print("Đã lưu kết quả vào happiness_log.csv")
