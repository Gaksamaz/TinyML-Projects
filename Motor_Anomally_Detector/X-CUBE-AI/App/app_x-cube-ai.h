/**
  ******************************************************************************
  * @file    app_x-cube-ai.h
  * @author  X-CUBE-AI C code generator
  * @brief   AI application header (simplified for inference only)
  ******************************************************************************
  */

#ifndef __APP_X_CUBE_AI_H
#define __APP_X_CUBE_AI_H

#ifdef __cplusplus
extern "C" {
#endif

/* USER CODE BEGIN includes */
#include "ai_platform.h"
#include "network.h"
#include "network_data.h"
/* USER CODE END includes */

/* USER CODE BEGIN defines */
/* USER CODE END defines */

/**
  * @brief  Initialize X-CUBE-AI
  * @retval None
  */
void MX_X_CUBE_AI_Init(void);

/**
  * @brief  Run AI inference
  * @param  input: pointer to input data (int8 array)
  * @param  output: pointer to output data (int8 array)
  * @retval None
  */
void MX_X_CUBE_AI_Process(ai_i8 *input, ai_i8 *output);

#ifdef __cplusplus
}
#endif

#endif /* __APP_X_CUBE_AI_H */
