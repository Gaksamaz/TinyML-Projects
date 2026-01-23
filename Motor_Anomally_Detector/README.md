#  TinyML Motor Anomaly Detection

Real-time motor fault detection system using TinyML on STM32F446RE microcontroller with MPU6050 accelerometer sensor.

##  Overview

This project implements an edge AI solution for predictive maintenance of industrial motors. The system collects vibration data from an MPU6050 sensor, extracts time-domain features, and uses a quantized neural network to detect motor anomalies in real-time.

**Key Features:**
- Dual-mode operation: Data Collection & AI Inference
- Real-time vibration analysis at 100Hz sampling rate
- Lightweight TinyML model (39 features, int8 quantization)
- On-device inference with <2 second latency
- Visual feedback via onboard LED

##  Hardware Requirements

- **Microcontroller:** STM32F446RE Nucleo board
- **Sensor:** MPU6050 (3-axis accelerometer/gyroscope)
- **Connections:**
  - SCL → PB8 (I2C1)
  - SDA → PB9 (I2C1)
  - VCC → 3.3V
  - GND → GND

##  Software Stack

- **IDE:** STM32CubeIDE
- **Framework:** STM32 HAL
- **AI:** X-CUBE-AI (STM32's ML framework)
- **Training:** Python (scikit-learn, TensorFlow Lite)
- **Serial Communication:** 115200 baud UART

##  Quick Start

### 1. Data Collection Mode

Collect training data from healthy and faulty motors:

```c
#define MODE_DATA_COLLECTION  // Uncomment this line
//#define MODE_AI_INFERENCE   // Comment this line
```

- Collects 10,000 samples at 100Hz (100 seconds)
- Outputs CSV format: `accel_x, accel_y, accel_z`
- LED toggles every 1000 samples as progress indicator

### 2. Model Training

Use the provided Python scripts to:
1. Load CSV data from healthy/faulty motors
2. Extract 39 statistical features per 128-sample window
3. Train a binary classifier (healthy vs. faulty)
4. Convert to TensorFlow Lite (int8 quantization)
5. Generate X-CUBE-AI compatible `.tflite` file

**Feature Set (13 per axis × 3 axes):**
- Statistical: Mean, Std, Variance, Min, Max, Peak-to-Peak, RMS, Median
- Frequency-domain approximations: FFT Mean, FFT Std, FFT Max
- Shape: Skewness, Kurtosis

### 3. AI Inference Mode

Deploy the trained model for real-time anomaly detection:

```c
//#define MODE_DATA_COLLECTION  // Comment this line
#define MODE_AI_INFERENCE       // Uncomment this line
```

**Update Scaler Parameters:**
After training, copy the normalization parameters from `scaler_params.npz` into `main.c`:

```c
const float scaler_mean[NUM_FEATURES] = { /* paste values */ };
const float scaler_scale[NUM_FEATURES] = { /* paste values */ };
```

## 📊 System Architecture

```
MPU6050 → STM32 I2C → Circular Buffer (128 samples)
                            ↓
                    Feature Extraction (39 features)
                            ↓
                    Normalization & Quantization
                            ↓
                    TinyML Model (int8)
                            ↓
                    Decision (Threshold = 0.5)
                            ↓
                    LED + UART Output
```

##  Configuration Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SAMPLING_RATE_MS` | 10 | 100Hz sampling rate |
| `WINDOW_SIZE` | 128 | Samples per inference window |
| `NUM_FEATURES` | 39 | Total extracted features |
| `THRESHOLD` | 0.5 | Anomaly detection threshold |
| `MAX_SAMPLES` | 10000 | Data collection sample count |

##  Performance Metrics

- **Inference Time:** ~200ms per window
- **Memory Usage:** <5KB RAM, ~20KB Flash (model)
- **Sampling Rate:** 100Hz (10ms period)
- **Window Duration:** 1.28 seconds (128 samples)

##  Troubleshooting

**Issue:** I2C device not found
- **Solution:** Check wiring, verify 0x68 address, use pull-up resistors if needed

**Issue:** AI inference not starting
- **Solution:** Verify X-CUBE-AI network is properly initialized and scaler parameters are updated

##  Serial Output Examples

**Data Collection Mode:**
```
============================================
   MPU6050 Data Collection Mode
============================================
Samples to collect: 10000
Sampling rate: 100 Hz

--- DATA START ---
accel_x,accel_y,accel_z
-3826,14532,1024
-3801,14556,1008
...
```

**AI Inference Mode:**
```
============================================
   TinyML Motor Anomaly Detection
   STM32F446RE + MPU6050 + X-CUBE-AI
============================================

Collecting: 32/128
Collecting: 64/128
Collecting: 96/128
Collecting: 128/128

>>> Analyzing window...
✓ Motor OK (Score: 0.123)

>>> Analyzing window...
⚠️ FAULT DETECTED! (Score: 0.847)
```

##  Project Structure

```
Motor_Anomally_Detector/
├── Core/
│   ├── Src/
│   │   └── main.c              # Main application code
│   └── Inc/
│       ├── main.h
│       └── mpu6050.h           # MPU6050 driver header
├── X-CUBE-AI/
│   └── App/
│       └── network_*.c/h       # Generated AI model
├── Data_Colection
│   ├── data_collection.py      # Serial data logger
│
|──Model_Training   
│   └── scalar_params.py      # Export normalization params
|   ├── train_model.py          # ML training pipeline
└── README.md
```

##  Future Improvements

- [ ] Add multi-class fault classification (bearing, unbalance, misalignment)
- [ ] Implement frequency-domain features (FFT)
- [ ] Add low-power mode with interrupt-based sampling
- [ ] Wireless data transmission (BLE/Wi-Fi)
- [ ] Implement online learning for model adaptation

##  License

This project is open-source and available under the MIT License.

##  Author

**Gaksamaz**  
GitHub: [@Gaksamaz](https://github.com/Gaksamaz)

##  Acknowledgments

- STMicroelectronics for X-CUBE-AI framework
- TensorFlow Lite for Microcontrollers
- MPU6050 community drivers
