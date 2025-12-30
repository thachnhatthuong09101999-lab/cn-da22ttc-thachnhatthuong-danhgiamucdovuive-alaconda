import os
from deepface import DeepFace
import pickle

FACE_DB = 'students_faces'
embeddings = {}

for filename in os.listdir(FACE_DB):
    if filename.endswith(".jpg"):
        path = os.path.join(FACE_DB, filename)
        try:
            embedding = DeepFace.represent(img_path=path, model_name='Facenet', enforce_detection=False)[0]["embedding"]
            student_id = filename.split('.')[0]
            embeddings[student_id] = embedding
            print(f" Đã thêm: {student_id}")
        except:
            print(f" Lỗi với: {filename}")

with open('embeddings.pkl', 'wb') as f:
    pickle.dump(embeddings, f)

print("embeddings.pkl đã được tạo thành công.")
