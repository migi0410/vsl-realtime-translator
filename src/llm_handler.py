import os
import time
import requests
import google.generativeai as genai

# Import cấu hình
from config import GEMINI_API_KEY, MAX_LATENCY_MS, BASE_DIR

# ==========================================
# CẤU HÌNH CLOUD LLM (GEMINI)
# ==========================================
genai.configure(api_key=GEMINI_API_KEY)
generation_config = {
  "temperature": 0.2, 
  "top_p": 0.95,
  "top_k": 64,
  "max_output_tokens": 128,
}
cloud_model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config
)

# Biến toàn cục để chứa mô hình Offline (Tránh việc gọi lại nhiều lần gây tốn RAM)
local_slm = None 

# ==========================================
# HÀM LAZY LOAD OFFLINE MODEL
# ==========================================
def load_local_model():
    """Chỉ nạp mô hình Qwen vào RAM khi bị rớt mạng."""
    global local_slm
    if local_slm is None:
        print("⏳ [EDGE] Đang đánh thức mô hình Qwen Offline... (Chỉ tốn thời gian lần đầu)")
        try:
            from llama_cpp import Llama
            
            # Đường dẫn trỏ tới file mô hình Qwen bạn vừa tải
            model_path = os.path.join(BASE_DIR, "models", "edge_models", "qwen2-1_5b-instruct-q4_k_m.gguf")
            
            if not os.path.exists(model_path):
                print(f"❌ LỖI: Không tìm thấy file mô hình tại {model_path}")
                return False

            # Nạp mô hình vào RAM (n_ctx là số lượng token tối đa)
            local_slm = Llama(model_path=model_path, n_ctx=256, verbose=False)
            print("✅ [EDGE] Qwen đã sẵn sàng tác chiến Offline!")
            return True
        except Exception as e:
            print(f"❌ Lỗi khi nạp mô hình Local: {e}")
            return False
    return True

# ==========================================
# CÁC HÀM XỬ LÝ DỊCH THUẬT
# ==========================================
def check_network_latency():
    """Đo Ping tới máy chủ Google."""
    try:
        start_time = time.time()
        requests.get("https://generativelanguage.googleapis.com", timeout=1.0)
        return (time.time() - start_time) * 1000
    except requests.exceptions.RequestException:
        return float('inf') # Trả về vô cực nếu mất mạng

def call_gemini_cloud(gloss_sequence):
    """Đường dẫn Chính (Primary Path)."""
    gloss_text = " - ".join(gloss_sequence)
    prompt = f"Bạn là chuyên gia Ngôn ngữ Ký hiệu Việt Nam. Dịch chuỗi từ khóa sau thành câu tiếng Việt tự nhiên nhất. Chỉ in ra kết quả.\nChuỗi từ khóa: {gloss_text}"
    
    try:
        response = cloud_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"⚠️ Cloud LLM thất bại: {e}")
        return call_qwen_edge(gloss_sequence)

def call_qwen_edge(gloss_sequence):
    """Đường dẫn Dự phòng (Fallback Path) sử dụng Qwen Local."""
    gloss_text = " - ".join(gloss_sequence)
    
    # Kích hoạt Lazy Load
    if not load_local_model():
        return f"[Lỗi Offline] {gloss_text}"
    
    print(f"⚡ [EDGE] Đang xử lý: {gloss_text}")
    
    # Prompt chuẩn định dạng ChatML của dòng Qwen
    prompt = f"<|im_start|>system\nBạn là người phiên dịch Ngôn ngữ Ký hiệu. Hãy chuyển các từ khóa thành câu tiếng Việt hoàn chỉnh, ngắn gọn.<|im_end|>\n<|im_start|>user\nTừ khóa: {gloss_text}<|im_end|>\n<|im_start|>assistant\n"
    
    try:
        # Chạy suy luận cục bộ
        response = local_slm(
            prompt, 
            max_tokens=64, 
            stop=["<|im_end|>"], 
            echo=False
        )
        return response['choices'][0]['text'].strip()
    except Exception as e:
        print(f"❌ Lỗi suy luận Offline: {e}")
        return f"[Fallback RAW] {gloss_text}"

def translate_glosses(gloss_sequence):
    """Router điều hướng luồng thông minh."""
    if not gloss_sequence:
        return ""
        
    print("\n🔍 Đang đo Ping mạng (Heartbeat Check)...")
    latency = check_network_latency()
    
    if latency < MAX_LATENCY_MS:
        print(f"🌐 Ping: {latency:.1f}ms -> Định tuyến: CLOUD (Gemini)")
        return call_gemini_cloud(gloss_sequence)
    else:
        print(f"⚠️ Ping: {latency:.1f}ms (Mạng yếu/Mất mạng) -> Định tuyến: EDGE (Qwen Local)")
        return call_qwen_edge(gloss_sequence)