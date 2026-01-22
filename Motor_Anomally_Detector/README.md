Motor Anomaly Detection with TinyML 🚀
This project implements an end-to-end TinyML solution to detect motor vibration anomalies in real-time. It uses an STM32F446RE Nucleo microcontroller, an MPU6050 accelerometer, and an optimized Neural Network model deployed via ST X-CUBE-AI.

🛠️ Tech Stack
Hardware: STM32F446RE (Cortex-M4), MPU6050 Accelerometer.

Firmware: C (STM32 HAL), CMSIS-DSP (for FFT).

AI/ML: Python, TensorFlow Lite, Scikit-learn.

Tools: STM32CubeIDE, X-CUBE-AI, Jupyter Notebook.

🧠 Key Features
Dual Mode Firmware: Toggle between high-speed Data Collection (CSV via Serial) and Real-time Inference.

Signal Processing: Advanced feature extraction including Mean, RMS, Std, Peak-to-Peak, and FFT (Frequency Domain) analysis.

Optimized Model: INT8 quantized Neural Network for low-latency execution on the edge.

Real-time Feedback: Visual alerts via onboard LEDs and detailed probability scores via Serial Monitor.

🚀 Quick Start
Hardware: Connect MPU6050 to STM32 (I2C1: PB8-SCL, PB9-SDA).

Collect Data: Set #define MODE_DATA_COLLECTION in main.c and run scripts/data_logger.py.

Train: generate the model.tflite and scaler_params.npz.

Deploy: Import the model into STM32CubeIDE using X-CUBE-AI, switch to #define MODE_AI_INFERENCE, and flash the device.

📈 Performance
Inference Latency: < 5ms

Accuracy: ~98% (Tested on various vibration profiles)

Memory Footprint: ~30KB Flash / ~8KB RAM
