import pandas as pd
import matplotlib.pyplot as plt

# Two CSV files
CSV_FILE_1 = 'mpu6050_vibration_data_broken.csv'
CSV_FILE_2 = 'mpu6050_vibration_data.csv'  

try:
    # Read CSV files
    df1 = pd.read_csv(CSV_FILE_1)
    df2 = pd.read_csv(CSV_FILE_2)
    
    print("File 1 - First 5 rows:")
    print(df1.head())
    print("\nFile 2 - First 5 rows:")
    print(df2.head())
    
    # Create plots - two subplots stacked vertically
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    # First file plot
    ax1.plot(df1['accel_x'], label='X Acceleration', color='red', alpha=0.7)
    ax1.plot(df1['accel_y'], label='Y Acceleration', color='green', alpha=0.7)
    ax1.plot(df1['accel_z'], label='Z Acceleration', color='blue', alpha=0.7)
    ax1.set_title('Motor Vibration - Broken (Faulty)')
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Raw Sensor Value (LSB)')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Second file plot
    ax2.plot(df2['accel_x'], label='X Acceleration', color='red', alpha=0.7)
    ax2.plot(df2['accel_y'], label='Y Acceleration', color='green', alpha=0.7)
    ax2.plot(df2['accel_z'], label='Z Acceleration', color='blue', alpha=0.7)
    ax2.set_title('Motor Vibration - Normal (Healthy)')
    ax2.set_xlabel('Sample Index')
    ax2.set_ylabel('Raw Sensor Value (LSB)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    
except FileNotFoundError as e:
    print(f"Error: File not found - {e}")
except Exception as e:
    print(f"An error occurred: {e}")
