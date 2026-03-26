import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate, Reshape
from config import SEQ_LENGTH, NUM_LANDMARKS, COORD_DIM, NUM_CLASSES

def build_multistream_lstm():
    """
    Xây dựng kiến trúc Multi-Stream LSTM tách biệt luồng Cử chỉ (Tay/Thân) 
    và luồng Biểu cảm (Khuôn mặt) để tránh hiện tượng "Masking".
    """
    # 1. Định nghĩa Input: Ma trận 3D (30 frames, 99 landmarks, 3 coords)
    inputs = Input(shape=(SEQ_LENGTH, NUM_LANDMARKS, COORD_DIM), name="input_landmarks")

    # ---------------------------------------------------------
    # NHÁNH 1: GESTURE STREAM (67 điểm tay và thân)
    # Lấy từ index 0 đến 66
    # ---------------------------------------------------------
    # Slicing tensor
    gesture_slice = inputs[:, :, :67, :] 
    # Flatten thành (30, 67*3 = 201)
    gesture_flat = Reshape((SEQ_LENGTH, 67 * COORD_DIM), name="gesture_reshape")(gesture_slice)
    
    # Các lớp LSTM cho cử chỉ tay (Cần biểu diễn phức tạp hơn nên dùng 128 units)
    x_gesture = LSTM(128, return_sequences=True, name="gesture_lstm_1")(gesture_flat)
    x_gesture = Dropout(0.3, name="gesture_drop_1")(x_gesture)
    x_gesture = LSTM(128, return_sequences=False, name="gesture_lstm_2")(x_gesture)
    x_gesture = Dropout(0.3, name="gesture_drop_2")(x_gesture)

    # ---------------------------------------------------------
    # NHÁNH 2: FACE STREAM (32 điểm khuôn mặt)
    # Lấy từ index 67 đến 98
    # ---------------------------------------------------------
    # Slicing tensor
    face_slice = inputs[:, :, 67:, :] 
    # Flatten thành (30, 32*3 = 96)
    face_flat = Reshape((SEQ_LENGTH, 32 * COORD_DIM), name="face_reshape")(face_slice)
    
    # Lớp LSTM cho khuôn mặt (Chỉ cần 64 units vì không gian chuyển động nhỏ hơn)
    x_face = LSTM(64, return_sequences=False, name="face_lstm_1")(face_flat)
    x_face = Dropout(0.3, name="face_drop_1")(x_face)

    # ---------------------------------------------------------
    # LATE FUSION (Hợp nhất 2 luồng)
    # ---------------------------------------------------------
    merged = Concatenate(name="late_fusion")([x_gesture, x_face])
    
    # Lớp phân loại (Classification Layer)
    dense_1 = Dense(128, activation='relu', name="dense_fusion")(merged)
    dropout_final = Dropout(0.4, name="drop_fusion")(dense_1)
    
    outputs = Dense(NUM_CLASSES, activation='softmax', name="output_softmax")(dropout_final)

    # Tạo mô hình hoàn chỉnh
    model = Model(inputs=inputs, outputs=outputs, name="VSL_MultiStream_LSTM")
    
    # Compile mô hình
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    # Test thử kiến trúc ngay khi chạy file này
    model = build_multistream_lstm()
    model.summary()
    print("✅ Đã khởi tạo thành công kiến trúc Multi-Stream LSTM!")