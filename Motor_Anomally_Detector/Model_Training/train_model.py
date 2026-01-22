import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import os

# Define data directory
DATA_DIR = os.path.expanduser('~/Desktop/TinyML/Motor_Anomally_Detector/Data_Colection')

print("=" * 50)
print("TinyML Motor Fault Detection - Training")
print("=" * 50)

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1/6] Loading data...")

# Create file paths
broken_file = os.path.join(DATA_DIR, 'mpu6050_vibration_data_broken.csv')
normal_file = os.path.join(DATA_DIR, 'mpu6050_vibration_data.csv')

# Check if files exist
if not os.path.exists(broken_file):
    print(f"❌ ERROR: {broken_file} not found!")
    exit(1)
if not os.path.exists(normal_file):
    print(f"❌ ERROR: {normal_file} not found!")
    exit(1)

# Read CSV files
df_broken = pd.read_csv(broken_file)
df_normal = pd.read_csv(normal_file)

print(f"  ✓ Broken: {len(df_broken)} samples")
print(f"  ✓ Normal: {len(df_normal)} samples")

# ============================================
# 2. FEATURE EXTRACTION
# ============================================
print("\n[2/6] Extracting features...")

def extract_features(data, window_size=128, overlap=64):
    """
    Window-based feature extraction
    window_size: Number of samples per window (128 = ~1.28 seconds @ 100Hz)
    overlap: Window shift size
    """
    features = []
    
    for i in range(0, len(data) - window_size, overlap):
        window = data[i:i+window_size]
        
        feature_vector = []
        
        # Features for each axis
        for axis in ['accel_x', 'accel_y', 'accel_z']:
            values = window[axis].values
            
            # Time-domain features
            feature_vector.append(np.mean(values))                 # Mean
            feature_vector.append(np.std(values))                  # Standard deviation
            feature_vector.append(np.var(values))                  # Variance
            feature_vector.append(np.min(values))                  # Minimum
            feature_vector.append(np.max(values))                  # Maximum
            feature_vector.append(np.max(values) - np.min(values)) # Peak-to-peak
            feature_vector.append(np.sqrt(np.mean(values**2)))     # RMS (IMPORTANT for vibration!)
            feature_vector.append(np.median(values))               # Median
            
            # Statistical features
            feature_vector.append(pd.Series(values).skew())        # Skewness
            feature_vector.append(pd.Series(values).kurtosis())    # Kurtosis
            
            # Frequency-domain features (FFT)
            fft = np.fft.fft(values)
            fft_abs = np.abs(fft[:len(fft)//2])
            feature_vector.append(np.mean(fft_abs))                # FFT mean
            feature_vector.append(np.std(fft_abs))                 # FFT std
            feature_vector.append(np.max(fft_abs))                 # FFT max
            
        features.append(feature_vector)
    
    return np.array(features)

# Extract features
X_broken = extract_features(df_broken)
X_normal = extract_features(df_normal)

print(f"  ✓ Broken: {X_broken.shape[0]} windows, {X_broken.shape[1]} features")
print(f"  ✓ Normal: {X_normal.shape[0]} windows, {X_normal.shape[1]} features")

# ============================================
# 3. DATASET PREPARATION
# ============================================
print("\n[3/6] Preparing dataset...")

# Create labels
y_broken = np.ones(len(X_broken))   # 1 = Faulty
y_normal = np.zeros(len(X_normal))  # 0 = Normal

# Combine data
X = np.vstack([X_broken, X_normal])
y = np.hstack([y_broken, y_normal])

# Shuffle and split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  ✓ Training samples: {len(X_train)}")
print(f"  ✓ Test samples: {len(X_test)}")

# Normalization (VERY IMPORTANT!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("  ✓ Features normalized")

# ============================================
# 4. MODEL CREATION
# ============================================
print("\n[4/6] Creating model...")

model = keras.Sequential([
    # Input layer
    keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    keras.layers.Dropout(0.3),
    
    # Hidden layer
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dropout(0.3),
    
    # Hidden layer
    keras.layers.Dense(16, activation='relu'),
    
    # Output layer
    keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall')
    ]
)

print(model.summary())

# ============================================
# 5. MODEL TRAINING
# ============================================
print("\n[5/6] Training model...")

# Early stopping (prevents overfitting)
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ============================================
# 6. EVALUATION
# ============================================
print("\n[6/6] Evaluating model...")

test_loss, test_acc, test_precision, test_recall = model.evaluate(
    X_test_scaled, y_test, verbose=0
)

print("\n" + "=" * 50)
print("RESULTS")
print("=" * 50)
print(f"Test Accuracy:  {test_acc*100:.2f}%")
print(f"Test Precision: {test_precision*100:.2f}%")
print(f"Test Recall:    {test_recall*100:.2f}%")
print(f"F1-Score:       {2*(test_precision*test_recall)/(test_precision+test_recall)*100:.2f}%")

# Confusion Matrix
from sklearn.metrics import confusion_matrix

y_pred = (model.predict(X_test_scaled) > 0.5).astype(int).flatten()
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(f"              Predicted")
print(f"              Normal  Broken")
print(f"Actual Normal   {cm[0,0]:4d}   {cm[0,1]:4d}")
print(f"       Broken   {cm[1,0]:4d}   {cm[1,1]:4d}")

# ============================================
# 7. CONVERT TO TFLITE
# ============================================
print("\n[7/7] Converting to TensorFlow Lite...")

# Quantization (INT8) - optimized for STM32
def representative_dataset():
    for i in range(100):
        yield [X_train_scaled[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

# Save model
with open('motor_fault_detection.tflite', 'wb') as f:
    f.write(tflite_model)

print(f"  ✓ Model size: {len(tflite_model)/1024:.2f} KB")

# Save scaler parameters (for STM32 usage)
np.savez(
    'scaler_params.npz',
    mean=scaler.mean_,
    scale=scaler.scale_
)

print("  ✓ Scaler parameters saved")

# ============================================
# 8. PLOTS
# ============================================
print("\n[8/8] Generating plots...")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Accuracy plot
axes[0, 0].plot(history.history['accuracy'], label='Train')
axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
axes[0, 0].set_title('Model Accuracy')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Loss plot
axes[0, 1].plot(history.history['loss'], label='Train')
axes[0, 1].plot(history.history['val_loss'], label='Validation')
axes[0, 1].set_title('Model Loss')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Confusion matrix plot
import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
axes[1, 0].set_title('Confusion Matrix')
axes[1, 0].set_ylabel('Actual')
axes[1, 0].set_xlabel('Predicted')

# Prediction distribution
predictions = model.predict(X_test_scaled).flatten()
axes[1, 1].hist(predictions[y_test == 0], bins=50, alpha=0.5, label='Normal', color='green')
axes[1, 1].hist(predictions[y_test == 1], bins=50, alpha=0.5, label='Broken', color='red')
axes[1, 1].axvline(0.5, color='black', linestyle='--', label='Threshold')
axes[1, 1].set_title('Prediction Distribution')
axes[1, 1].set_xlabel('Prediction Score')
axes[1, 1].set_ylabel('Count')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150)
plt.show()

print("\n  Done!")
print("    Model: motor_fault_detection.tflite")
print("    Scaler: scaler_params.npz")
print("    Plots: training_results.png")
