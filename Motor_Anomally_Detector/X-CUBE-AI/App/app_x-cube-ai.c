/**
  ******************************************************************************
  * @file    app_x-cube-ai.c
  * @author  X-CUBE-AI C code generator
  * @brief   AI application
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2024 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */

/* Includes ------------------------------------------------------------------*/
#include "app_x-cube-ai.h"

/* USER CODE BEGIN includes */
#include "ai_platform.h"
#include "network.h"
#include "network_data.h"
/* USER CODE END includes */

/* USER CODE BEGIN PV */
/* Global AI objects */
static ai_handle network = AI_HANDLE_NULL;
static ai_buffer* ai_input;
static ai_buffer* ai_output;

/* Activations buffer */
AI_ALIGNED(4)
static ai_u8 activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];
/* USER CODE END PV */

/* USER CODE BEGIN 0 */
/* USER CODE END 0 */

/*
 * Init function
 */
void MX_X_CUBE_AI_Init(void)
{
    /* USER CODE BEGIN 5 */
	 ai_error err;

	    err = ai_network_create(&network, AI_NETWORK_DATA_CONFIG);
	    if (err.type != AI_ERROR_NONE)
	    {
	        // BURAYA MESAJ EKLE
	        UART_Send("ERROR: Network create failed!\r\n");
	        while(1);
	    }

	    const ai_network_params params = {
	        AI_NETWORK_DATA_WEIGHTS(ai_network_data_weights_get()),
	        AI_NETWORK_DATA_ACTIVATIONS(activations)
	    };

	    if (!ai_network_init(network, &params))
	    {
	        // BURAYA MESAJ EKLE
	        UART_Send("ERROR: Network init failed!\r\n");
	        while(1);
	    }

	    ai_input = ai_network_inputs_get(network, NULL);
	    ai_output = ai_network_outputs_get(network, NULL);

    /* USER CODE END 5 */
}

/*
 * Process function
 */
void MX_X_CUBE_AI_Process(ai_i8 *input, ai_i8 *output)
{
    /* USER CODE BEGIN 6 */
    ai_i32 batch;

    ai_input[0].data = AI_HANDLE_PTR(input);
    ai_output[0].data = AI_HANDLE_PTR(output);

    batch = ai_network_run(network, ai_input, ai_output);

    if (batch != 1) {
        /* Error */
    }
    /* USER CODE END 6 */
}

/* USER CODE BEGIN 2 */
/* USER CODE END 2 */
