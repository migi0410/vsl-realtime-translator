import os
import sys
import cv2
import json
import time
import numpy as np
import tensorflow as tf
from collections import deque

# Đảm bảo Python nhận diện được thư mục src
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import mediapipe as mp
from src.config import MODEL_DIR, DATA_DIR, SEQ_LENGTH, FACE_INDICES, CONFIDENCE_THRESHOLD
from src.llm_handler import translate_glosses

# ==========================================
# HÀM TRÍCH XUẤT ĐIỂM MỐC (Dành cho Real-time)
# ==========================================
def extract_landmarks_realtime(results):
    frame_data = np.zeros((99, 3))
    nose_coords = np.array([0.0, 0.0, 0.0])
    
    if results.pose_landmarks:
        nose = results.pose_landmarks.landmark[0]
        nose_coords = np.array([nose.x, nose.y, nose.z])
        for i in range(25):
            lm = results.pose_landmarks.landmark[i]
            frame_data[i] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            frame_data[25 + i] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            frame_data[46 + i] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    if results.face_landmarks:
        for idx, face_idx in enumerate(FACE_INDICES):
            lm = results.face_landmarks.landmark[face_idx]
            frame_data[67 + idx] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    return frame_data

# ==========================================
# HÀM CHÍNH - KHỞI CHẠY ỨNG DỤNG
# ==========================================
def run_app():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("🚀 ĐANG KHỞI ĐỘNG HỆ THỐNG DỊCH THUẬT VSL...")

    # 1. Kiểm tra và Load Label Map
    map_path = os.path.join(DATA_DIR, "label_map.json")
    if not os.path.exists(map_path):
        print("❌ LỖI: Không tìm thấy label_map.json. Hãy chắc chắn bạn đã train model!")
        return
        
    with open(map_path, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    actions = {v: k for k, v in label_map.items()}

    # 2. Load Model LSTM
    model_path = os.path.join(MODEL_DIR, "best_vsl_model.h5")
    if not os.path.exists(model_path):
        print("❌ LỖI: Không tìm thấy file model.h5. Bạn đã train xong chưa?")
        return
        
    print("⏳ Đang nạp mô hình Multi-Stream LSTM vào bộ nhớ...")
    model = tf.keras.models.load_model(model_path)
    print("✅ Hệ thống AI đã sẵn sàng!\n")

    # 3. Khởi tạo các biến Logic
    sequence = deque(maxlen=SEQ_LENGTH)
    predictions = deque(maxlen=10)
    gloss_sentence = []
    
    current_word = "-"
    current_conf = 0.0
    final_translation = "Xin chao! Hay bat dau ky hieu..."
    last_sign_time = time.time()
    is_translating = False

    # 4. Mở Webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Lật khung hình cho thuận mắt (hiệu ứng gương)
            frame = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            
            # Khôi phục cờ writeable để vẽ đè UI lên
            image_rgb.flags.writeable = True

            # --- LUỒNG XỬ LÝ AI ---
            keypoints = extract_landmarks_realtime(results)
            sequence.append(keypoints)

            if len(sequence) == SEQ_LENGTH:
                # Predict
                input_data = np.expand_dims(list(sequence), axis=0)
                res = model.predict(input_data, verbose=0)[0]
                
                predicted_class = np.argmax(res)
                current_conf = res[predicted_class]
                predictions.append(predicted_class)

                # Logic chốt từ (Peak Detection & Thresholding)
                if current_conf > CONFIDENCE_THRESHOLD:
                    if len(set(predictions)) == 1: # Ổn định trong 10 frames
                        word = actions[predicted_class]
                        
                        if len(gloss_sentence) > 0:
                            if word != gloss_sentence[-1]: # Tránh lặp từ liên tục
                                gloss_sentence.append(word)
                                last_sign_time = time.time()
                        else:
                            gloss_sentence.append(word)
                            last_sign_time = time.time()
                
                current_word = actions[predicted_class]

            # --- GỌI LLM KHI DỪNG KÝ 2.5 GIÂY ---
            time_since_last_sign = time.time() - last_sign_time
            if len(gloss_sentence) > 0 and time_since_last_sign > 2.5 and not is_translating:
                is_translating = True
                final_translation = "Dang dich thuat..."
                
                # Vẽ tạm UI đang dịch để người dùng biết máy đang nghĩ
                cv2.putText(frame, final_translation, (20, 680), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow('VSL Real-time Translator', frame)
                cv2.waitKey(1)
                
                # Gọi Router mạng (Gemini/Qwen)
                final_translation = translate_glosses(gloss_sentence)
                gloss_sentence = [] # Reset lại để nhận câu mới
                is_translating = False

            # ==========================================
            # GIAO DIỆN NGƯỜI DÙNG (UI/UX)
            # ==========================================
            # 1. Vẽ khung xương mờ để người dùng biết mình đang đứng đúng góc
            mp.solutions.drawing_utils.draw_landmarks(
                frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                mp.solutions.drawing_utils.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                mp.solutions.drawing_utils.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
            )

            # 2. Thanh trạng thái trên cùng (Từ vựng đang dự đoán)
            cv2.rectangle(frame, (0, 0), (1280, 60), (40, 40, 40), -1)
            cv2.putText(frame, f"Live Model: {current_word} ({current_conf*100:.0f}%)", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # 3. Hàng đợi Gloss (Các từ đã chốt)
            cv2.rectangle(frame, (0, 60), (1280, 110), (100, 50, 0), -1)
            gloss_display = " -> ".join(gloss_sentence)
            cv2.putText(frame, f"Glosses: {gloss_display}", (20, 95), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2, cv2.LINE_AA)

            # 4. Khung kết quả dịch tiếng Việt tự nhiên (Dưới cùng)
            cv2.rectangle(frame, (0, 620), (1280, 720), (0, 100, 0), -1)
            cv2.putText(frame, final_translation, (20, 680), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)

            # 5. Nút thoát
            cv2.putText(frame, "Nhan 'Q' de thoat", (1080, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

            # Hiển thị
            cv2.imshow('VSL Real-time Translator', frame)

            # Xử lý thoát
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("🛑 Đã đóng ứng dụng.")
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_app()