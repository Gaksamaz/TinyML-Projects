import serial
import csv
import time

# ===== SERIAL CONFIG =====
PORT = '/dev/ttyACM0'        
BAUDRATE = 115200
TIMEOUT = 1

# ===== OUTPUT FILE =====
CSV_FILE = 'mpu6050_vibration_data_broken.csv'

ser = serial.Serial(PORT, BAUDRATE, timeout=TIMEOUT)
print(f"Connected to {PORT}")

time.sleep(2)  # Allow STM32 to reset

with open(CSV_FILE, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['accel_x', 'accel_y', 'accel_z'])  # CSV header

    print("Recording data... Press CTRL+C to stop.")

    try:
        while True:
            line = ser.readline().decode('utf-8').strip()

            # Skip empty lines and debug messages
            if not line or "DATA" in line or "MPU" in line:
                continue

            parts = line.split(',')

            if len(parts) == 3:
                try:
                    ax = int(parts[0])
                    ay = int(parts[1])
                    az = int(parts[2])
                    writer.writerow([ax, ay, az])
                    print(ax, ay, az)
                except ValueError:
                    pass

    except KeyboardInterrupt:
        print("\nRecording stopped.")

ser.close()
print(f"Data saved to {CSV_FILE}")
