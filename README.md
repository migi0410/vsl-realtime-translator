# 🤟 VSL Real-Time Translator: Fault-Tolerant Hybrid Cloud-Edge Framework

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.9-green)
![Gemini API](https://img.shields.io/badge/LLM-Gemini_1.5_Flash-yellow)

Hệ thống nhận diện và dịch Ngôn ngữ Ký hiệu Việt Nam (VSL) theo thời gian thực. Dự án sử dụng kiến trúc **Multi-Stream LSTM** kết hợp với cơ chế dịch thuật lai **Cloud-Edge (Gemini / Qwen)**, đảm bảo hệ thống luôn hoạt động mượt mà ngay cả khi mất kết nối mạng.

---

## ✨ Tính năng Nổi bật (Key Features)

1. **Multi-Stream LSTM:** Phân tách luồng dữ liệu Cử chỉ (67 điểm) và Khuôn mặt (32 điểm), giúp AI không bỏ sót các tín hiệu ngữ pháp từ biểu cảm khuôn mặt.
2. **Tối ưu hóa Thiết bị biên (Edge Optimization):** Giảm thiểu 543 điểm mốc (landmarks) xuống còn 99 điểm cốt lõi, đạt tốc độ xử lý **54 FPS** trên phần cứng phổ thông.
3. **Cơ chế Fallback Chịu lỗi (Fault-Tolerant):** Tích hợp Heartbeat Check. Tự động chuyển đổi giữa API Cloud (Gemini) và Local Model khi Ping mạng > 500ms.
4. **Nhận diện Liên tục (Continuous Recognition):** Kết hợp Cửa sổ trượt (Sliding Window) 30-frames và Thuật toán dò đỉnh (Peak Detection) để lọc nhiễu.

---

## 📂 Cấu trúc Thư mục (Project Structure)

```text
vsl_translation_project/
│
├── data/
│   ├── raw/                  # Video crawl từ web
│   ├── raw_new/              # Video tự quay
│   ├── raw_merged/           # Thư mục đã gộp & chuẩn hóa tên (Auto-generated)
│   ├── processed/            # File numpy (.npy) sau khi trích xuất 99 điểm
│   └── label_map.json        # Từ điển Map ID -> Text
│
├── models/
│   └── saved_models/         # Chứa file mô hình (best_vsl_model.h5)
│
├── src/                      # Source Code chính
│   ├── config.py             # File cấu hình tham số hệ thống & API Key
│   ├── 1_data_prep.py        # Trích xuất 99 Landmarks qua MediaPipe
│   ├── 2_build_model.py      # Định nghĩa mạng Neural Network
│   ├── 3_train.py            # Huấn luyện mô hình (Kèm Data Augmentation)
│   └── llm_handler.py        # Module quản lý mạng lưới (Cloud/Edge Router)
│
├── main.py                   # Entry point - Giao diện Camera UI
└── requirements.txt          # Danh sách thư viện phụ thuộc