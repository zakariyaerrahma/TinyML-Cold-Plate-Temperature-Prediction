import tensorflow as tf
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent

model_path = root / "models" / "cold_plate_int8.tflite"
scaler_path = root / "models" / "scaler.json"

interpreter = tf.lite.Interpreter(
    model_path=str(model_path)
)
interpreter.allocate_tensors()

print("\n===== INPUT =====")
for item in interpreter.get_input_details():
    print("Shape:", item["shape"])
    print("Type:", item["dtype"])
    print("Quantization:", item["quantization"])

print("\n===== OUTPUT =====")
for item in interpreter.get_output_details():
    print("Shape:", item["shape"])
    print("Type:", item["dtype"])
    print("Quantization:", item["quantization"])

print("\n===== SCALER =====")
with open(scaler_path, "r") as f:
    print(json.dumps(json.load(f), indent=4))