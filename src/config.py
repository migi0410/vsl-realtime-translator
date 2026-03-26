import os
import numpy as np

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN (PATHS)
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
HITL_DIR = os.path.join(DATA_DIR, "hitl_collection")
MODEL_DIR = os.path.join(BASE_DIR, "models", "saved_models")

# ==========================================
# 2. CẤU HÌNH DỮ LIỆU & HUẤN LUYỆN (HYPERPARAMETERS)
# ==========================================
NUM_CLASSES = 100           # Số lượng từ vựng VSL mục tiêu
SEQ_LENGTH = 30             # Số khung hình cho mỗi chuỗi (Sliding Window)
NUM_LANDMARKS = 99          # Tổng số điểm mốc (Pose: 25, Hands: 42, Face: 32)
COORD_DIM = 3               # Tọa độ 3D (x, y, z)

# Training params
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

# ==========================================
# 3. CHỈ SỐ MEDIA PIPE (INDICES)
# ==========================================
# 32 điểm bao quanh môi và lông mày để nhận diện ngữ pháp (Face Stream)
FACE_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    33, 133, 362, 263, 70, 63, 105, 66, 336, 296, 334, 293
]

# ==========================================
# 4. CẤU HÌNH INFERENCE & FALLBACK (LLM)
# ==========================================
CONFIDENCE_THRESHOLD = 0.85 # Ngưỡng xác suất để chốt từ
PEAK_PATIENCE = 5           # Số frame tối thiểu giữ được xác suất cao (Tránh nhiễu)
MAX_LATENCY_MS = 500        # Nếu Ping LLM > 500ms -> Chuyển sang Edge LLM (Offline)

# API Keys (Nên dùng biến môi trường trong thực tế)
GEMINI_API_KEY = "AIzaSyBtBCA7S8T7rMLf45GnwlhjFmkPL4y0D6o"