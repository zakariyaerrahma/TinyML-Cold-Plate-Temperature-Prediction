
#include <Arduino.h>
#include <math.h>
#include <ESP_TF.h>

#include "model_data.h"
#include "model_config.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

constexpr int kTensorArenaSize = 20 * 1024;

alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Broches des 4 potentiometres
const int pins[4] = {34, 35, 32, 33};

// Limites du dataset
const float temp_min[4] = {
    4.164676f,
    5.572025f,
    36.106608f,
    18.066265f
};

const float temp_max[4] = {
    56.754598f,
    55.559630f,
    64.606608f,
    29.549368f
};

float temperatures[4];

// ==========================================
// 1. LECTURE DES TEMPERATURES
// ==========================================

void readTemperatures() {

    for (int i = 0; i < 4; i++) {

        int raw = analogRead(pins[i]);

        temperatures[i] = temp_min[i] +
            (raw / 4095.0f) *
            (temp_max[i] - temp_min[i]);
    }
}

// ==========================================
// 2. PREDICTION TINYML
// ==========================================

void predictTemperature() {

    readTemperatures();

    // Normalisation et quantification INT8
    for (int i = 0; i < 4; i++) {

        float normalized =
            (temperatures[i] - scaler_mean[i])
            / scaler_scale[i];

        int32_t quantized =
            (int32_t)roundf(normalized / input_scale)
            + input_zero_point;

        quantized = constrain(quantized, -128, 127);

        input->data.int8[i] = (int8_t)quantized;
    }

    // Mesure precise du temps d'inference
    uint32_t start = micros();

    TfLiteStatus status = interpreter->Invoke();

    uint32_t elapsed = micros() - start;

    if (status != kTfLiteOk) {

        Serial.println("Erreur Invoke()");
        return;
    }

    // Recuperation de la prediction INT8
    int8_t prediction_int8 = output->data.int8[0];

    // Dequantification en degres Celsius
    float predicted_temperature =
        ((int32_t)prediction_int8 - output_zero_point)
        * output_scale;

    // ======================================
    // AFFICHAGE
    // ======================================

    Serial.println("\n================================");
    Serial.println("TINYML COLD PLATE PREDICTION");

    Serial.printf(
        "Centre  : %.2f C\n",
        temperatures[0]
    );

    Serial.printf(
        "Bord    : %.2f C\n",
        temperatures[1]
    );

    Serial.printf(
        "Support : %.2f C\n",
        temperatures[2]
    );

    Serial.printf(
        "Air     : %.2f C\n",
        temperatures[3]
    );

    Serial.println("--------------------------------");

    Serial.printf(
        "Temperature predite dans 60s : %.2f C\n",
        predicted_temperature
    );

    Serial.printf(
        "Inference : %lu us\n",
        (unsigned long)elapsed
    );

    // ======================================
    // CSV POUR LES RESULTATS
    // ======================================

    Serial.printf(
        "CSV,%.2f,%.2f,%.2f,%.2f,%.2f,%lu\n",
        temperatures[0],
        temperatures[1],
        temperatures[2],
        temperatures[3],
        predicted_temperature,
        (unsigned long)elapsed
    );
}

// ==========================================
// 3. INITIALISATION
// ==========================================

void setup() {

    Serial.begin(115200);

    delay(2000);

    Serial.println("TINYML COLD PLATE");

    Serial.println(
        "CSV_HEADER,temp_center,temp_edge,temp_support,"
        "temp_air,predicted_temp_60s,inference_us"
    );

    for (int i = 0; i < 4; i++) {

        pinMode(pins[i], INPUT);
    }

    // Chargement du modele
    model = tflite::GetModel(cold_plate_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {

        Serial.println("Version modele incompatible");
        return;
    }

    // Resolver
    static tflite::MicroMutableOpResolver<1> resolver;

    if (resolver.AddFullyConnected() != kTfLiteOk) {

        Serial.println("Erreur resolver");
        return;
    }

    // Creation de l'interpreteur
    static tflite::MicroInterpreter static_interpreter(
        model,
        resolver,
        tensor_arena,
        kTensorArenaSize
    );

    interpreter = &static_interpreter;

    // Allocation des tenseurs
    if (interpreter->AllocateTensors() != kTfLiteOk) {

        Serial.println("AllocateTensors FAILED");
        interpreter = nullptr;
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    if (input == nullptr || output == nullptr) {

        Serial.println("Tenseurs introuvables");
        interpreter = nullptr;
        return;
    }

    // Verification des types
    if (input->type != kTfLiteInt8 ||
        output->type != kTfLiteInt8) {

        Serial.println("Type de tenseur incompatible");
        interpreter = nullptr;
        return;
    }

    // Verification des dimensions
    if (input->dims->size != 2 ||
        input->dims->data[0] != 1 ||
        input->dims->data[1] != 4 ||
        output->dims->size != 2 ||
        output->dims->data[0] != 1 ||
        output->dims->data[1] != 1) {

        Serial.println("Dimensions des tenseurs invalides");
        interpreter = nullptr;
        return;
    }

    // Verification des parametres de quantification
    if (fabsf(input->params.scale - input_scale) > 1e-6f ||
        input->params.zero_point != input_zero_point ||
        fabsf(output->params.scale - output_scale) > 1e-6f ||
        output->params.zero_point != output_zero_point) {

        Serial.println("Erreur: quantification incompatible");
        interpreter = nullptr;
        return;
    }

    Serial.println("Modele TinyML initialise !");
    Serial.println("Dimensions : [1,4] -> [1,1]");
    Serial.println("Quantification INT8 : OK");
    Serial.println("Pret pour les predictions !");
}

// ==========================================
// 4. BOUCLE PRINCIPALE
// ==========================================

void loop() {

    if (interpreter != nullptr) {

        predictTemperature();
    }

    delay(3000);
}
