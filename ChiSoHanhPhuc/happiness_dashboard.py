import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import cv2
from fer import FER
import tempfile
import os

st.set_page_config(page_title="Phân tích biểu cảm khuôn mặt", layout="wide")

st.title("Hệ thống phân tích biểu cảm khuôn mặt sinh viên trong lớp học")

# -------------------- HÀM NHẬN DIỆN CẢM XÚC --------------------
def calculate_happiness_index(emotion, score):
    if emotion == 'happy':
        return score * 100
    elif emotion == 'neutral':
        return score * 50
    elif emotion in ['sad', 'angry', 'disgust', 'fear']:
        return score * 10
    else:
        return 0

def run_emotion_recognition():
    cap = cv2.VideoCapture(0)
    detector = FER(mtcnn=True)
    emotion_log = pd.DataFrame(columns=["timestamp", "emotion", "score", "happiness_index"])

    st.info("Nhấn **Q** trên cửa sổ webcam để thoát quá trình nhận dạng...")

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

            # Vẽ khung và text
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f'{emotion} ({score:.2f})', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            cv2.putText(frame, f'Happiness: {happiness_index:.0f}', (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Real-Time Emotion Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    emotion_log.to_csv("happiness_log.csv", index=False)
    st.success("Đã lưu kết quả vào *happiness_log.csv*.")

# -------------------- NÚT NHẬN DẠNG --------------------
if st.button("Nhận dạng cảm xúc qua webcam"):
    run_emotion_recognition()

# -------------------- LOAD DỮ LIỆU --------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("happiness_log.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except FileNotFoundError:
        return pd.DataFrame(columns=["timestamp", "emotion", "score", "happiness_index"])

df = load_data()

if df.empty:
    st.warning("Không có dữ liệu. Hãy nhấn nút '📷 Nhận dạng cảm xúc' để bắt đầu.")
else:
    # -------------------- BỘ LỌC --------------------
    st.sidebar.header("Bộ lọc dữ liệu")

    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    start_date = st.sidebar.date_input("Từ ngày", value=min_date, min_value=min_date, max_value=max_date)
    end_date = st.sidebar.date_input("Đến ngày", value=max_date, min_value=min_date, max_value=max_date)

    happiness_min, happiness_max = st.sidebar.slider(
        "Lọc theo chỉ số hạnh phúc (%)",
        0, 100, (0, 100)
    )

    available_emotions = sorted(df["emotion"].dropna().unique().tolist())
    selected_emotions = st.sidebar.multiselect(
        "Chọn loại biểu cảm",
        options=available_emotions,
        default=available_emotions
    )

    filtered_df = df[
        (df["timestamp"].dt.date >= start_date) &
        (df["timestamp"].dt.date <= end_date) &
        (df["happiness_index"] >= happiness_min) &
        (df["happiness_index"] <= happiness_max) &
        (df["emotion"].isin(selected_emotions))
    ]

    # -------------------- GIAO DIỆN --------------------
    st.sidebar.markdown("---")
    option = st.sidebar.radio(
        "Chọn nội dung hiển thị:",
        ["Dữ liệu cảm xúc", "Biểu đồ hạnh phúc", "Tỷ lệ biểu cảm", "Tải dữ liệu"]
    )

    if filtered_df.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc được chọn.")
    else:
        if option == " Dữ liệu cảm xúc":
            st.subheader(" Dữ liệu cảm xúc sau khi lọc")
            st.dataframe(filtered_df.tail(50), use_container_width=True)

        elif option == " Biểu đồ hạnh phúc":
            st.subheader(" Biểu đồ mức độ hạnh phúc theo thời gian")
            fig, ax = plt.subplots()
            ax.plot(filtered_df["timestamp"], filtered_df["happiness_index"], marker='o', linestyle='-', color='green')
            ax.set_xlabel("Thời gian")
            ax.set_ylabel("Chỉ số hạnh phúc (%)")
            ax.set_title("Biến động hạnh phúc theo thời gian")
            ax.grid(True)
            st.pyplot(fig)

        elif option == " Tỷ lệ biểu cảm":
            st.subheader(" Tỷ lệ các biểu cảm khuôn mặt")
            emotion_counts = filtered_df["emotion"].value_counts()
            fig2, ax2 = plt.subplots()
            ax2.pie(emotion_counts, labels=emotion_counts.index, autopct='%1.1f%%', startangle=90)
            ax2.axis('equal')
            st.pyplot(fig2)

        elif option == " Tải dữ liệu":
            st.subheader(" Tải dữ liệu đã lọc")
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Tải file CSV",
                data=csv,
                file_name='filtered_happiness_log.csv',
                mime='text/csv'
            )
