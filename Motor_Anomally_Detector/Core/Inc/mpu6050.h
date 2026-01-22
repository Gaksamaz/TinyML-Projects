#ifndef INC_MPU6050_H_
#define INC_MPU6050_H_
#include "stm32f4xx_hal.h"
#include <stdint.h>

// MPU6050 I2C Address
#define MPU6050_ADDR (0x68 << 1)

// Register Addresses
#define MPU6050_WHO_AM_I       0x75
#define MPU6050_PWR_MGMT_1     0x6B
#define MPU6050_ACCEL_XOUT_H   0x3B
#define MPU6050_ACCEL_CONFIG   0x1C

// WHO_AM_I values for different MPU sensors
#define MPU6050_WHO_AM_I_VAL   0x68
#define MPU6500_WHO_AM_I_VAL   0x70
#define MPU9250_WHO_AM_I_VAL   0x71

// Data Structure
typedef struct {
    int16_t accel_x;
    int16_t accel_y;
    int16_t accel_z;
} MPU6050_Data;

// Functions
uint8_t MPU6050_Init(I2C_HandleTypeDef *hi2c);
void MPU6050_Read_Accel(I2C_HandleTypeDef *hi2c, MPU6050_Data *data);

#endif /* INC_MPU6050_H_ */
