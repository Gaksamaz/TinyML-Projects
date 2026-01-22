/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : MPU6050 Dual Mode - Data Collection / TinyML Inference
  ******************************************************************************
  * MODE_DATA_COLLECTION: CSV data (10000 samples, 100Hz)
  * MODE_AI_INFERENCE:    TinyML real-time motor fault detection
  *
  * To switch modes, simply change the #define lines!
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "app_x-cube-ai.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "mpu6050.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

// X-CUBE-AI is only required in inference mode.
#ifdef MODE_AI_INFERENCE
#include "app_x-cube-ai.h"
#endif
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

// ============================================================
// MODE SELECTION - Uncomment only one!
// ============================================================

#define MODE_DATA_COLLECTION    // CSV data collection mode
//#define MODE_AI_INFERENCE        // TinyML real-time inference mode

// ============================================================

// Common settings
#define SAMPLING_RATE_MS 10      // 10ms = 100Hz sampling rate

// Data Collection settings
#ifdef MODE_DATA_COLLECTION
#define MAX_SAMPLES 10000        // Total number of samples to collect
#define PROGRESS_INTERVAL 1000   // Toggle LED every 1000 samples
#endif

// AI Inference settings
#ifdef MODE_AI_INFERENCE
#define WINDOW_SIZE 128          // Feature extraction window size
#define NUM_FEATURES 39          // Total number of features (13 per axis)
#define THRESHOLD 0.5f           // Decision threshold (>0.5 = Faulty)
#endif


/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
I2C_HandleTypeDef hi2c1;

UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */

// LD2 LED Pin (Nucleo onboard green LED)
#ifndef LD2_Pin
#define LD2_Pin GPIO_PIN_5
#endif
#ifndef LD2_GPIO_Port
#define LD2_GPIO_Port GPIOA
#endif

// MPU6050 data structure
MPU6050_Data mpu_data;
char msg[200];

// ============================================================
// DATA COLLECTION MODE - Variables
// ============================================================
#ifdef MODE_DATA_COLLECTION

uint32_t sample_count = 0;

// TinyML Configuration
#define SAMPLING_RATE_MS 10      // 10ms = 100Hz
#define MAX_SAMPLES 10000        // 10000 samples (100 seconds)
#define PROGRESS_INTERVAL 1000   // LED toggle interval

#endif // MODE_DATA_COLLECTION

// ============================================================
// AI INFERENCE MODE - Variables
// ============================================================
#ifdef MODE_AI_INFERENCE

// Sample buffers (circular)
int16_t accel_x_buffer[WINDOW_SIZE];
int16_t accel_y_buffer[WINDOW_SIZE];
int16_t accel_z_buffer[WINDOW_SIZE];
uint16_t buffer_index = 0;

// Feature extraction
float features[NUM_FEATURES];

// AI buffers
ai_i8 ai_input[AI_NETWORK_IN_1_SIZE];
ai_i8 ai_output[AI_NETWORK_OUT_1_SIZE];

// ============================================================
// SCALER PARAMETERS - copy from python
// ============================================================
// TODO: After running train_model.py, copy the values
// from scaler_params.npz here!

const float scaler_mean[NUM_FEATURES] = {

	-15960.801537f, 733.858305f, 540699.321482f, -17881.661290f, -14029.306452f,
	3852.354839f, 15977.730794f, -15989.241935f, -0.158260f, 0.152065f,
	37847.250508f, 252688.928269f, 2042982.596774f, 728.403478f, 336.948713f,
    113873.260254f, -181.000000f, 1523.451613f, 1704.451613f, 803.000116f,
	743.129032f, -0.012274f, -0.036510f, 4397.173964f, 11446.914999f,
	93235.645161f, 726.122480f, 612.677873f, 376512.889436f, -1303.612903f,
	2147.370968f, 3450.983871f, 953.326762f, 802.338710f, -0.706932f,
	1.113494f, 6375.803494f, 11949.868538f, 92943.677419f,
};

const float scaler_scale[NUM_FEATURES] = {
	41.257517f, 46.382218f, 67540.329686f, 171.066526f, 261.322017f,
	306.749246f, 41.302254f, 49.314064f, 0.185328f, 0.291223f,
	418.694327f, 650.579763f, 5280.962208f, 42.455816f, 18.407200f,
	12347.602683f, 175.187365f, 57.327209f, 179.862822f, 37.923567f,
	46.672325f, 0.221091f, 0.364978f, 174.656929f, 665.968162f,
	5434.344439f, 108.919074f, 33.744829f, 41112.435501f, 193.836592f,
	185.856147f, 246.085088f, 82.451160f, 132.682187f, 0.193159f,
	0.464713f, 323.695297f, 1588.832135f, 13941.641493f,
};

// AI quantization parameters (From the X-CUBE-AI analysis report)
const float AI_INPUT_SCALE = 0.034266364f;
const int8_t AI_INPUT_ZERO_POINT = -28;
const float AI_OUTPUT_SCALE = 0.003906250f;
const int8_t AI_OUTPUT_ZERO_POINT = -128;

#endif // MODE_AI_INFERENCE

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_I2C1_Init(void);
static void MX_USART2_UART_Init(void);
/* USER CODE BEGIN PFP */

void UART_Send(char *text);

#ifdef MODE_AI_INFERENCE
// Feature extraction functions
float calculate_mean(int16_t *data, uint16_t len);
float calculate_std(int16_t *data, uint16_t len, float mean);
float calculate_rms(int16_t *data, uint16_t len);
void extract_features_simple(int16_t *ax, int16_t *ay, int16_t *az, float *feat);

// AI functions
void normalize_and_quantize(float *features, ai_i8 *quantized);
float dequantize_output(ai_i8 output);
#endif

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

// ============================================================
// COMMON FUNCTIONS
// ============================================================

void UART_Send(char *text)
{
    HAL_UART_Transmit(&huart2, (uint8_t*)text, strlen(text), 5000);
}

// ============================================================
// AI INFERENCE MODE - Helper Functions
// ============================================================
#ifdef MODE_AI_INFERENCE

float calculate_mean(int16_t *data, uint16_t len)
{
    float sum = 0;
    for(uint16_t i = 0; i < len; i++) {
        sum += (float)data[i];
    }
    return sum / len;
}

float calculate_std(int16_t *data, uint16_t len, float mean)
{
    float sum = 0;
    for(uint16_t i = 0; i < len; i++) {
        float diff = (float)data[i] - mean;
        sum += diff * diff;
    }
    return sqrtf(sum / len);
}

float calculate_rms(int16_t *data, uint16_t len)
{
    float sum = 0;
    for(uint16_t i = 0; i < len; i++) {
        float val = (float)data[i];
        sum += val * val;
    }
    return sqrtf(sum / len);
}

void extract_features_simple(int16_t *ax, int16_t *ay, int16_t *az, float *feat)
{
    uint16_t idx = 0;
    int16_t *axes[3] = {ax, ay, az};

    // For every axis (X, Y, Z)
    for(uint8_t axis = 0; axis < 3; axis++)
    {
        int16_t *data = axes[axis];

        // 1. Mean
        float mean = calculate_mean(data, WINDOW_SIZE);
        feat[idx++] = mean;

        // 2. Standard Deviation
        float std = calculate_std(data, WINDOW_SIZE, mean);
        feat[idx++] = std;

        // 3. Variance
        feat[idx++] = std * std;

        // 4-5. Min, Max
        int16_t min_val = data[0], max_val = data[0];
        for(uint16_t i = 1; i < WINDOW_SIZE; i++) {
            if(data[i] < min_val) min_val = data[i];
            if(data[i] > max_val) max_val = data[i];
        }
        feat[idx++] = (float)min_val;
        feat[idx++] = (float)max_val;

        // 6. Peak-to-peak
        feat[idx++] = (float)(max_val - min_val);

        // 7. RMS (Root Mean Square)
        feat[idx++] = calculate_rms(data, WINDOW_SIZE);

        // 8. Median (basitleştirilmiş - ortanca değer)
        feat[idx++] = (float)data[WINDOW_SIZE/2];

        // 9-10. Skewness & Kurtosis (Simplified – set to 0)
        feat[idx++] = 0.0f;
        feat[idx++] = 0.0f;

        // 11-13. FFT features (Simplified)
        // Time-domain approximation instead of a true FFT
        feat[idx++] = fabsf(mean);      // FFT mean approx
        feat[idx++] = std;              // FFT std approx
        feat[idx++] = (float)max_val;   // FFT max approx
    }
}

void normalize_and_quantize(float *features, ai_i8 *quantized)
{
    for(uint16_t i = 0; i < NUM_FEATURES; i++)
    {
        // Z-score normalization: (x - mean) / std
        float normalized = (features[i] - scaler_mean[i]) / scaler_scale[i];

        // Quantize to int8: Q = (X / scale) + zero_point
        float quantized_float = (normalized / AI_INPUT_SCALE) + AI_INPUT_ZERO_POINT;

        // Clamp to int8 range [-128, 127]
        if(quantized_float > 127.0f) quantized_float = 127.0f;
        if(quantized_float < -128.0f) quantized_float = -128.0f;

        quantized[i] = (ai_i8)quantized_float;
    }
}

float dequantize_output(ai_i8 output)
{
    // Dequantize: X = (Q - zero_point) * scale
    return ((float)output - AI_OUTPUT_ZERO_POINT) * AI_OUTPUT_SCALE;
}

#endif // MODE_AI_INFERENCE

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_I2C1_Init();
  MX_USART2_UART_Init();
  MX_X_CUBE_AI_Init();
  /* USER CODE BEGIN 2 */

  // X-CUBE-AI start inference mode
#ifdef MODE_AI_INFERENCE
  MX_X_CUBE_AI_Init();
#endif

  HAL_Delay(1000);

  // ============================================================
  // MODE-SPECIFIC INITIALIZATION
  // ============================================================

#ifdef MODE_DATA_COLLECTION
  // ========== DATA COLLECTION MODE ==========

  UART_Send("\r\n");
  UART_Send("============================================\r\n");
  UART_Send("   MPU6050 Data Collection Mode\r\n");
  UART_Send("============================================\r\n\r\n");

  sprintf(msg, "Samples to collect: %lu\r\n", (unsigned long)MAX_SAMPLES);
  UART_Send(msg);
  sprintf(msg, "Sampling rate: %d Hz\r\n\r\n", 1000/SAMPLING_RATE_MS);
  UART_Send(msg);

  // I2C scan
  UART_Send("Scanning I2C bus...\r\n");
  uint8_t found = 0;
  for (uint8_t i = 1; i < 128; i++)
  {
      if (HAL_I2C_IsDeviceReady(&hi2c1, i << 1, 1, 10) == HAL_OK)
      {
          sprintf(msg, "  Device found at: 0x%02X\r\n", i);
          UART_Send(msg);
          found = 1;
      }
  }

  if (!found)
  {
      UART_Send("\r\nERROR: No I2C devices found!\r\n");
      UART_Send("Check connections and try again.\r\n");
      while(1)
      {
          HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
          HAL_Delay(100);
      }
  }

  // Initialize MPU6050
  UART_Send("\r\nInitializing MPU6050...\r\n");
  uint8_t init_result = MPU6050_Init(&hi2c1);

  if (init_result == 0)
  {
      UART_Send("  MPU6050: OK\r\n");
  }
  else
  {
      sprintf(msg, "  MPU6050: FAILED (Error code: %d)\r\n", init_result);
      UART_Send(msg);

      // Try to read WHO_AM_I register for debugging
      uint8_t whoami;
      HAL_I2C_Mem_Read(&hi2c1, 0xD0, 0x75, 1, &whoami, 1, 1000);
      sprintf(msg, "  WHO_AM_I register: 0x%02X (should be 0x68)\r\n", whoami);
      UART_Send(msg);

      while(1)
      {
          HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
          HAL_Delay(250);
      }
  }

  // Countdown
  UART_Send("\r\nStarting data collection in:\r\n");
  for(int i = 3; i > 0; i--)
  {
      sprintf(msg, "  %d...\r\n", i);
      UART_Send(msg);
      HAL_Delay(1000);
  }

  UART_Send("\r\n--- DATA START ---\r\n");
  UART_Send("accel_x,accel_y,accel_z\r\n");

#elif defined(MODE_AI_INFERENCE)
  // ========== AI INFERENCE MODE ==========

  UART_Send("\r\n");
  UART_Send("============================================\r\n");
  UART_Send("   TinyML Motor Anomaly Detection\r\n");
  UART_Send("   STM32F446RE + MPU6050 + X-CUBE-AI\r\n");
  UART_Send("============================================\r\n\r\n");

  // I2C scan
  UART_Send("Scanning I2C bus...\r\n");
  uint8_t found = 0;
  for (uint8_t i = 1; i < 128; i++)
  {
      if (HAL_I2C_IsDeviceReady(&hi2c1, i << 1, 1, 10) == HAL_OK)
      {
          sprintf(msg, "  Device found at: 0x%02X\r\n", i);
          UART_Send(msg);
          found = 1;
      }
  }

  if (!found)
  {
      UART_Send("\r\nERROR: No I2C devices found!\r\n");
      UART_Send("Check connections and try again.\r\n");
      while(1)
      {
          HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
          HAL_Delay(100);
      }
  }

  // Initialize MPU6050
  UART_Send("\r\nInitializing MPU6050...\r\n");
  uint8_t init_result = MPU6050_Init(&hi2c1);

  if (init_result == 0)
  {
      UART_Send("  MPU6050: OK\r\n");
  }
  else
  {
      sprintf(msg, "  MPU6050: FAILED (Error code: %d)\r\n", init_result);
      UART_Send(msg);
      while(1)
      {
          HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
          HAL_Delay(250);
      }
  }

  // AI Model information
  UART_Send("\r\nAI Model Configuration:\r\n");
  sprintf(msg, "  Input size:    %d bytes (int8)\r\n", AI_NETWORK_IN_1_SIZE);
  UART_Send(msg);
  sprintf(msg, "  Output size:   %d byte (int8)\r\n", AI_NETWORK_OUT_1_SIZE);
  UART_Send(msg);
  sprintf(msg, "  Window size:   %d samples\r\n", WINDOW_SIZE);
  UART_Send(msg);
  sprintf(msg, "  Features:      %d per window\r\n", NUM_FEATURES);
  UART_Send(msg);
  sprintf(msg, "  Threshold:     %.2f\r\n", THRESHOLD);
  UART_Send(msg);

  UART_Send("\r\n--- REAL-TIME INFERENCE STARTED ---\r\n");
  UART_Send("Collecting first window (128 samples)...\r\n\r\n");

#endif

  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  /* Infinite loop */
    /* USER CODE BEGIN WHILE */
    while (1)
    {
      /* USER CODE END WHILE */

      /* USER CODE BEGIN 3 */

      // ============================================================
      // MODE-SPECIFIC MAIN LOOP
      // ============================================================

  #ifdef MODE_DATA_COLLECTION
      // ========== DATA COLLECTION LOOP ==========

    	if (sample_count < MAX_SAMPLES)
    	    {
    	        // Read accelerometer
    	        MPU6050_Read_Accel(&hi2c1, &mpu_data);

    	        // Send RAW CSV data
    	        sprintf(msg, "%d,%d,%d\r\n",
    	                mpu_data.accel_x,
    	                mpu_data.accel_y,
    	                mpu_data.accel_z);
    	        UART_Send(msg);

    	        sample_count++;

    	        // LED progress indicator
    	        if (sample_count % PROGRESS_INTERVAL == 0)
    	        {
    	            HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
    	        }

    	        HAL_Delay(SAMPLING_RATE_MS);
    	    }
    	    else
    	    {
    	        // Collection complete
    	        if (sample_count == MAX_SAMPLES)
    	        {
    	            UART_Send("\r\n--- DATA COMPLETE ---\r\n");
    	            sprintf(msg, "Total: %lu samples\r\n", (unsigned long)sample_count);
    	            UART_Send(msg);
    	            sample_count++;
    	        }

    	        // Blink LED slowly
    	        HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin);
    	        HAL_Delay(500);
    	    }

  #elif defined(MODE_AI_INFERENCE)
      // ========== AI INFERENCE LOOP ==========

      MPU6050_Read_Accel(&hi2c1, &mpu_data);

      accel_x_buffer[buffer_index] = mpu_data.accel_x;
      accel_y_buffer[buffer_index] = mpu_data.accel_y;
      accel_z_buffer[buffer_index] = mpu_data.accel_z;

      buffer_index++;

      if(buffer_index >= WINDOW_SIZE)
      {
          buffer_index = 0;

          extract_features_simple(accel_x_buffer, accel_y_buffer, accel_z_buffer, features);
          normalize_and_quantize(features, ai_input);

          // DOĞRU KULLANIM - parametrelerle
          MX_X_CUBE_AI_Process(ai_input, ai_output);

          float prediction = dequantize_output(ai_output[0]);

          if(prediction > THRESHOLD)
          {
              sprintf(msg, ">>> FAULT! Score: %.3f <<<\r\n", prediction);
              UART_Send(msg);
              HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_SET);
          }
          else
          {
              sprintf(msg, "OK (%.3f)\r\n", prediction);
              UART_Send(msg);
              HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);
          }
      }

      HAL_Delay(SAMPLING_RATE_MS);
  #endif

    }
    /* USER CODE END 3 */

  }
  /* USER CODE END 3 */


/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 180;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
  RCC_OscInitStruct.PLL.PLLQ = 2;
  RCC_OscInitStruct.PLL.PLLR = 2;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Activate the Over-Drive mode
  */
  if (HAL_PWREx_EnableOverDrive() != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_5) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */

  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.ClockSpeed = 100000;
  hi2c1.Init.DutyCycle = I2C_DUTYCYCLE_2;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{

  /* USER CODE BEGIN USART2_Init 0 */

  /* USER CODE END USART2_Init 0 */

  /* USER CODE BEGIN USART2_Init 1 */

  /* USER CODE END USART2_Init 1 */
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 115200;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART2_Init 2 */

  /* USER CODE END USART2_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */
  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_5, GPIO_PIN_RESET);

  /*Configure GPIO pin : PA5 */
  GPIO_InitStruct.Pin = GPIO_PIN_5;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */
  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
