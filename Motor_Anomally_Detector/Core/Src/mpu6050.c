#include "mpu6050.h"

uint8_t MPU6050_Init(I2C_HandleTypeDef *hi2c)
{
    uint8_t check;
    uint8_t data;
    HAL_StatusTypeDef ret;

    // Reset the device
    data = 0x80;
    HAL_I2C_Mem_Write(hi2c, MPU6050_ADDR, MPU6050_PWR_MGMT_1, 1, &data, 1, 1000);
    HAL_Delay(100);

    // Exit sleep mode
    data = 0x00;
    ret = HAL_I2C_Mem_Write(hi2c, MPU6050_ADDR, MPU6050_PWR_MGMT_1, 1, &data, 1, 1000);
    if (ret != HAL_OK)
    {
        return 1;
    }
    HAL_Delay(10);

    // WHO_AM_I check - DÜZELTİLDİ: Read yerine Write vardı
    ret = HAL_I2C_Mem_Read(hi2c, MPU6050_ADDR, MPU6050_WHO_AM_I, 1, &check, 1, 1000);
    if (ret != HAL_OK)
    {
        return 2;
    }

    // Accept multiple MPU sensor types (MPU6050, MPU6500, MPU9250)
    if (check != MPU6050_WHO_AM_I_VAL &&
        check != MPU6500_WHO_AM_I_VAL &&
        check != MPU9250_WHO_AM_I_VAL)
    {
        return 3;
    }

    // Set accelerometer range to ±2g
    data = 0x00;
    ret = HAL_I2C_Mem_Write(hi2c, MPU6050_ADDR, MPU6050_ACCEL_CONFIG, 1, &data, 1, 1000);
    if (ret != HAL_OK)
    {
        return 4;
    }
    HAL_Delay(10);

    return 0;
}

void MPU6050_Read_Accel(I2C_HandleTypeDef *hi2c, MPU6050_Data *data)
{
    uint8_t raw_data[6];
    HAL_StatusTypeDef ret;

    // Read 6 bytes starting from ACCEL_XOUT_H
    ret = HAL_I2C_Mem_Read(hi2c, MPU6050_ADDR, MPU6050_ACCEL_XOUT_H, 1, raw_data, 6, 1000);

    if (ret == HAL_OK)
    {
        data->accel_x = (int16_t)(raw_data[0] << 8 | raw_data[1]);
        data->accel_y = (int16_t)(raw_data[2] << 8 | raw_data[3]);
        data->accel_z = (int16_t)(raw_data[4] << 8 | raw_data[5]);
    }
    else
    {
        data->accel_x = 0;
        data->accel_y = 0;
        data->accel_z = 0;
    }
}
