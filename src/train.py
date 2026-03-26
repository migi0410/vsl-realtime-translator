import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import Sequence
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# Import kiến trúc model và cấu hình
from config import DATA_DIR, PROCESSED_DIR, MODEL_DIR, SEQ_LENGTH, NUM_LANDMARKS, COORD_DIM, BATCH_SIZE, EPOCHS, NUM_CLASSES
from 2_build_model import build_multistream_lstm

class VSLDataGenerator(Sequence):
    def __init__(self, file_paths, labels, batch_size=32, is_training=True):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size
        self.is_training = is_training
        self.indexes = np.arange(len(self.file_paths))
        if self.is_training:
            np.random.shuffle(self.indexes)

    def __len__(self):
        return int(np.floor(len(self.file_paths) / self.batch_size))

    def on_epoch_end(self):
        if self.is_training:
            np.random.shuffle(self.indexes)

    def augment_data(self, data):
        # 1. Nhiễu Gaussian
        if np.random.rand() < 0.5:
            noise = np.random.normal(0, 0.005, data.shape)
            data = data + noise

        # 2. Dịch chuyển (Translation)
        if np.random.rand() < 0.5:
            shift = np.random.uniform(-0.05, 0.05, size=(3,))
            data = data + shift

        # 3. Xoay 3D (Rotation)
        if np.random.rand() < 0.5:
            angle = np.random.uniform(-15, 15)
            theta = np.radians(angle)
            c, s = np.cos(theta), np.sin(theta)
            R_y = np.array([
                [c, 0, s],
                [0, 1, 0],
                [-s, 0, c]
            ])
            data = data @ R_y

        return data

    def __getitem__(self, index):
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        X = np.empty((self.batch_size, SEQ_LENGTH, NUM_LANDMARKS, COORD_DIM))
        y = np.empty((self.batch_size, NUM_CLASSES), dtype=int)

        for i, idx in enumerate(batch_indexes):
            data = np.load(self.file_paths[idx])
            if self.is_training:
                data = self.augment_data(data)
            X[i] = data
            y[i] = self.labels[idx]

        return X, y

def load_dataset():
    """ Đọc đường dẫn và tạo nhãn """
    words = sorted([w for w in os.listdir(PROCESSED_DIR) if os.path.isdir(os.path.join(PROCESSED_DIR, w))])
    
    file_paths, labels = [], []
    label_map = {word: num for num, word in enumerate(words)}
    
    # LƯU LABEL MAP RA FILE JSON
    map_path = os.path.join(DATA_DIR, "label_map.json")
    with open(map_path, 'w', encoding='utf-8') as f:
        json.dump(label_map, f, ensure_ascii=False, indent=4)
    print(f"✅ Đã lưu Label Map tại: {map_path}")
    
    for word in words:
        word_dir = os.path.join(PROCESSED_DIR, word)
        for file in os.listdir(word_dir):
            if file.endswith(".npy"):
                file_paths.append(os.path.join(word_dir, file))
                label = np.zeros(NUM_CLASSES)
                label[label_map[word]] = 1
                labels.append(label)
                
    return np.array(file_paths), np.array(labels), label_map

def main():
    # 1. Tạo thư mục lưu model nếu chưa có
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    # 2. Load dữ liệu
    print("⏳ Đang nạp dữ liệu từ data/processed/...")
    X_paths, y_labels, label_map = load_dataset()
    
    # 3. Chia tập Train/Val (80% Train, 20% Validate)
    X_train, X_val, y_train, y_val = train_test_split(X_paths, y_labels, test_size=0.2, random_state=42)
    print(f"🎯 Số lượng mẫu: Train = {len(X_train)} | Validation = {len(X_val)}")
    
    # 4. Khởi tạo Data Generator
    train_gen = VSLDataGenerator(X_train, y_train, batch_size=BATCH_SIZE, is_training=True)
    val_gen = VSLDataGenerator(X_val, y_val, batch_size=BATCH_SIZE, is_training=False)
    
    # 5. Build Model
    model = build_multistream_lstm()
    
    # 6. Thiết lập Callbacks (Các mốc lưu model)
    best_model_path = os.path.join(MODEL_DIR, "best_vsl_model.h5")
    callbacks = [
        ModelCheckpoint(best_model_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5, verbose=1)
    ]

    # 7. BẮT ĐẦU HUẤN LUYỆN
    print("🚀 BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    print("🎉 Quá trình huấn luyện đã hoàn tất! Model xịn nhất đã được lưu.")

if __name__ == "__main__":
    main()