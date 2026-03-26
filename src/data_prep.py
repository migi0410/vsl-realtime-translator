import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
import concurrent.futures

# Import các tham số hệ thống từ file config.py vừa tạo
from config import BASE_DIR, DATA_DIR, PROCESSED_DIR, SEQ_LENGTH, FACE_INDICES

# Đường dẫn thư mục chứa video đã gộp
RAW_MERGED_DIR = os.path.join(DATA_DIR, "raw_merged")

# Khởi tạo MediaPipe Holistic
mp_holistic = mp.solutions.holistic

def extract_landmarks(results):
    """
    Trích xuất và chuẩn hóa 99 điểm mốc từ kết quả MediaPipe.
    """
    # Khởi tạo mảng rỗng chứa 99 điểm (mỗi điểm có 3 tọa độ x, y, z)
    frame_data = np.zeros((99, 3))
    nose_coords = np.array([0.0, 0.0, 0.0])
    
    # 1. Lấy tọa độ mũi làm gốc tọa độ (chuẩn hóa không gian)
    if results.pose_landmarks:
        nose = results.pose_landmarks.landmark[0]
        nose_coords = np.array([nose.x, nose.y, nose.z])

        # Trích xuất 25 điểm Pose (Thân trên)
        for i in range(25):
            lm = results.pose_landmarks.landmark[i]
            frame_data[i] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    # 2. Trích xuất 21 điểm Tay trái
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            frame_data[25 + i] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    # 3. Trích xuất 21 điểm Tay phải
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            frame_data[46 + i] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    # 4. Trích xuất 32 điểm Khuôn mặt (đã chọn lọc theo FACE_INDICES)
    if results.face_landmarks:
        for idx, face_idx in enumerate(FACE_INDICES):
            lm = results.face_landmarks.landmark[face_idx]
            frame_data[67 + idx] = np.array([lm.x, lm.y, lm.z]) - nose_coords

    return frame_data

def pad_or_truncate(video_data):
    """
    Ép video về đúng số lượng khung hình (SEQ_LENGTH = 30).
    """
    num_frames = video_data.shape[0]
    
    # Nếu video bị lỗi (không có frame nào)
    if num_frames == 0:
        return np.zeros((SEQ_LENGTH, 99, 3))
    
    # Nếu video dài hơn 30 frames -> Downsampling (Lấy mẫu đều)
    if num_frames > SEQ_LENGTH:
        indices = np.linspace(0, num_frames - 1, SEQ_LENGTH, dtype=int)
        return video_data[indices]
    
    # Nếu video ngắn hơn 30 frames -> Padding (Lặp lại frame cuối)
    elif num_frames < SEQ_LENGTH:
        padding_length = SEQ_LENGTH - num_frames
        padding = np.repeat(video_data[-1:], padding_length, axis=0)
        return np.vstack([video_data, padding])
        
    return video_data

def process_video(video_path):
    """
    Đọc video, chạy MediaPipe từng frame và trả về mảng tọa độ.
    """
    cap = cv2.VideoCapture(video_path)
    video_data = []

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # MediaPipe yêu cầu ảnh RGB
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            
            # Trích xuất 99 điểm và đưa vào mảng
            video_data.append(extract_landmarks(results))
            
    cap.release()
    return np.array(video_data)

def process_single_word(word):
    """
    Xử lý toàn bộ video của một từ vựng cụ thể.
    """
    word_dir = os.path.join(RAW_MERGED_DIR, word)
    if not os.path.isdir(word_dir):
        return
    
    # Tạo thư mục đích trong data/processed
    save_word_dir = os.path.join(PROCESSED_DIR, word)
    if not os.path.exists(save_word_dir):
        os.makedirs(save_word_dir)

    for video_name in os.listdir(word_dir):
        if not (video_name.endswith(".mp4") or video_name.endswith(".avi")):
            continue
        
        video_path = os.path.join(word_dir, video_name)
        save_path = os.path.join(save_word_dir, video_name.replace(".mp4", ".npy").replace(".avi", ".npy"))
        
        # Bỏ qua nếu file numpy đã tồn tại (Giúp resume khi code bị dừng giữa chừng)
        if os.path.exists(save_path):
            continue
            
        try:
            raw_data = process_video(video_path)
            final_data = pad_or_truncate(raw_data)
            np.save(save_path, final_data)
        except Exception as e:
            print(f"⚠️ Lỗi khi xử lý {video_path}: {e}")

def main():
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)

    if not os.path.exists(RAW_MERGED_DIR):
        print(f"❌ Không tìm thấy thư mục {RAW_MERGED_DIR}. Hãy chạy script merge data trước.")
        return

    words = [w for w in os.listdir(RAW_MERGED_DIR) if os.path.isdir(os.path.join(RAW_MERGED_DIR, w))]
    print(f"🚀 Bắt đầu trích xuất tọa độ cho {len(words)} từ vựng bằng Đa tiến trình...")
    
    # Sử dụng ProcessPoolExecutor để chạy song song (Tối đa hóa CPU)
    max_workers = min(6, os.cpu_count()) 
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_word, word) for word in words]
        for _ in tqdm(concurrent.futures.as_completed(futures), total=len(words), desc="Tiến độ tổng"):
            pass
            
    print("\n✅ Hoàn tất! Toàn bộ file .npy đã sẵn sàng trong thư mục data/processed/")

if __name__ == "__main__":
    main()