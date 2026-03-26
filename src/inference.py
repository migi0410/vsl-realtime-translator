import os
import cv2
import json
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque
import time
from llm_handler import translate_glosses

# Import cấu hình
from config import BASE_DIR, MODEL_DIR, DATA_DIR, SEQ_LENGTH, FACE_INDICES, CONFIDENCE_THRESHOLD

# --- HÀM TRÍCH XUẤT ĐIỂM MỐC (Giống file tiền xử lý) ---
def extract_landmarks_for_inference(results):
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

# --- HÀM GỌI LLM (GEMINI) DỊCH THUẬT ---
def translate_with_llm(gloss_sequence):
    """
    Giả lập hoặc gọi API thực tế để dịch chuỗi Gloss thành câu hoàn chỉnh.
    Ví dụ: ['TÔI', 'CƠM', 'ĂN'] -> 'Tôi đang ăn cơm.'
    """
    if not gloss_sequence:
        return ""
    
    gloss_text = " - ".join(gloss_sequence)
    print(f"🧠 Đang gửi lên LLM chuỗi: {gloss_text}")
    
    # ---------------------------------------------------------
    # TODO: Tích hợp Gemini API thực tế tại đây
    # Ví dụ prompt: "Dịch chuỗi từ khóa ngôn ngữ ký hiệu sau sang tiếng Việt tự nhiên: {gloss_text}"
    # ---------------------------------------------------------
    
    # Giả lập kết quả trả về cho nhanh (Mocking)
    return f"[Đã dịch]: Câu hoàn chỉnh từ ({gloss_text})"


def main():
    # 1. Load Label Map (Bộ từ điển)
    map_path = os.path.join(DATA_DIR, "label_map.json")
    if not os.path.exists(map_path):
        print("❌ Không tìm thấy label_map.json. Hãy chạy train.py trước!")
        return
        
    with open(map_path, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    # Đảo ngược dictionary: {0: 'CAM_ON', 1: 'XIN_CHAO'}
    actions = {v: k for k, v in label_map.items()}

    # 2. Load Model Keras đã train
    model_path = os.path.join(MODEL_DIR, "best_vsl_model.h5")
    if not os.path.exists(model_path):
        print("❌ Không tìm thấy model. Hãy chạy huấn luyện trước!")
        return
    print("⏳ Đang load model, vui lòng đợi...")
    model = tf.keras.models.load_model(model_path)
    print("✅ Load model thành công!")

    # 3. Khởi tạo các biến cho Sliding Window và Logic
    sequence = deque(maxlen=SEQ_LENGTH)  # Tự động đẩy frame cũ ra khi vượt quá 30
    gloss_sentence = []                  # Chứa các từ ghép lại
    predictions = deque(maxlen=10)       # Chứa 10 kết quả gần nhất để làm mượt (Peak Detection)
    
    current_action = "-"
    translated_text = ""
    last_action_time = time.time()       # Theo dõi thời gian ngưng ký

    # 4. Mở Camera
    cap = cv2.VideoCapture(0) # Số 0 là camera mặc định của laptop
    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Lật ảnh như gương để dễ nhìn
            frame = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            
            # --- BƯỚC 1: TRÍCH XUẤT & SLIDING WINDOW ---
            keypoints = extract_landmarks_for_inference(results)
            sequence.append(keypoints)

            # --- BƯỚC 2: PREDICTION CHỈ KHI ĐỦ 30 FRAMES ---
            if len(sequence) == SEQ_LENGTH:
                # Nạp ma trận (1, 30, 99, 3) vào model
                input_data = np.expand_dims(list(sequence), axis=0)
                res = model.predict(input_data, verbose=0)[0]
                
                predicted_class = np.argmax(res)
                confidence = res[predicted_class]
                
                predictions.append(predicted_class)

                # --- BƯỚC 3: PEAK DETECTION & LỌC NHIỄU ---
                # Điều kiện 1: Xác suất phải lớn hơn ngưỡng (VD: 0.85)
                # Điều kiện 2: 10 frame gần nhất phải dự đoán ra cùng 1 từ (Sự ổn định)
                if confidence > CONFIDENCE_THRESHOLD:
                    if len(set(predictions)) == 1: 
                        word = actions[predicted_class]
                        
                        # Điều kiện 3: Không lặp lại từ vừa mới nói
                        if len(gloss_sentence) > 0:
                            if word != gloss_sentence[-1]:
                                gloss_sentence.append(word)
                                last_action_time = time.time()
                        else:
                            gloss_sentence.append(word)
                            last_action_time = time.time()
                
                current_action = f"{actions[predicted_class]} ({confidence:.2f})"

            # --- BƯỚC 4: GỌI LLM KHI NGƯỜI DÙNG DỪNG KÝ ---
            # Nếu người dùng không thêm từ mới nào trong 3 giây -> Chốt câu và dịch
            if len(gloss_sentence) > 0 and (time.time() - last_action_time) > 3.0:
                translated_text = translate_glosses(gloss_sentence)
                gloss_sentence = [] # Reset lại mảng từ vựng cho câu mới

            # --- BƯỚC 5: HIỂN THỊ UI LÊN CAMERA ---
            # Vẽ thanh trạng thái trên cùng
            cv2.rectangle(frame, (0, 0), (640, 40), (245, 117, 16), -1)
            cv2.putText(frame, f"Real-time: {current_action}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            # Vẽ câu Gloss đang ghép
            cv2.rectangle(frame, (0, 40), (640, 80), (16, 117, 245), -1)
            cv2.putText(frame, "Glosses: " + " ".join(gloss_sentence), (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            # Vẽ kết quả dịch LLM ở dưới cùng
            cv2.rectangle(frame, (0, 430), (640, 480), (0, 150, 0), -1)
            cv2.putText(frame, translated_text, (10, 460), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow('VSL Real-time Translation', frame)

            # Bấm 'q' để thoát
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()