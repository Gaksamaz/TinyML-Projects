/**
  ******************************************************************************
  * @file    app_x-cube-ai.c
  * @author  X-CUBE-AI C code generator
  * @brief   AI application (simplified for inference only)
  ******************************************************************************
  */

/* Includes ------------------------------------------------------------------*/
#include "app_x-cube-ai.h"
#include "ai_platform.h"
#include "network.h"
#include "network_data.h"

/* USER CODE BEGIN includes */
/* USER CODE END includes */

/* USER CODE BEGIN initAndRun */
/* Global AI objects */
static ai_handle network = AI_HANDLE_NULL;
static ai_buffer* ai_input;
static ai_buffer* ai_output;

/* Activations buffer */
AI_ALIGNED(4)
static ai_u8 activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];

/* USER CODE END initAndRun */

/*
 * Init function to create and initialize the AI network
 */
void MX_X_CUBE_AI_Init(void)
{
    /* USER CODE BEGIN 5 */
    ai_error err;

    /* Create the network */
    err = ai_network_create(&network, AI_NETWORK_DATA_CONFIG);
    if (err.type != AI_ERROR_NONE)
    {
        /* Error - network creation failed */
        while(1);
    }

    /* Initialize the network */
    const ai_network_params params = {
        AI_NETWORK_DATA_WEIGHTS(ai_network_data_weights_get()),
        AI_NETWORK_DATA_ACTIVATIONS(activations)
    };

    if (!ai_network_init(network, &params))
    {
        /* Error - network initialization failed */
        while(1);
    }

    /* Get input/output buffers */
    ai_input = ai_network_inputs_get(network, NULL);
    ai_output = ai_network_outputs_get(network, NULL);
    /* USER CODE END 5 */
}

/*
 * Run inference
 */
void MX_X_CUBE_AI_Process(ai_i8 *input, ai_i8 *output)
{
    /* USER CODE BEGIN 6 */
    ai_i32 batch;

    /* Set input data */
    ai_input[0].data = AI_HANDLE_PTR(input);

    /* Set output data */
    ai_output[0].data = AI_HANDLE_PTR(output);

    /* Run inference */
    batch = ai_network_run(network, ai_input, ai_output);

    if (batch != 1) {
        /* Error handling */
    }
    /* USER CODE END 6 */
}
