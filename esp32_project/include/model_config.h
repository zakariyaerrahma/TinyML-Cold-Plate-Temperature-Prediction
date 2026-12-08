#pragma once

// StandardScaler parameters
const float scaler_mean[4] = {
    37.38713914f,
    38.43903003f,
    51.06187793f,
    23.17492580f
};

const float scaler_scale[4] = {
    11.72798973f,
    10.66909801f,
    8.80182394f,
    3.80458574f
};

// INT8 input quantization
const float input_scale = 0.0185044892f;
const int input_zero_point = 36;

// INT8 output quantization
const float output_scale = 0.2228450477f;
const int output_zero_point = -128;