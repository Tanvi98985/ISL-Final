import torch
import onnx
import sys
import os

# Add the parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_best import DualHandGCN, TemporalGCN, WEIGHTS_FILE

print(f"Loading weights from {WEIGHTS_FILE}...")
ckpt = torch.load(WEIGHTS_FILE, map_location="cpu", weights_only=False)

# Assuming 36 classes (0-9 + A-Z) but safely defaulting
num_classes = ckpt.get("num_classes", 36)
model_type = ckpt.get("model_type", "DualHandGCN")

if model_type == "TemporalGCN":
    print("Model type: TemporalGCN (LSTM). Using sequence input shape (1, 8, 316)")
    model = TemporalGCN(num_classes=num_classes)
    dummy_input = torch.randn(1, 8, 316)
else:
    print("Model type: DualHandGCN (Static). Using single-frame input shape (1, 316)")
    model = DualHandGCN(num_classes=num_classes)
    dummy_input = torch.randn(1, 316)

model.load_state_dict(ckpt["model_state"])
model.eval()

onnx_path = WEIGHTS_FILE.replace(".pth", ".onnx")
print(f"Exporting to {onnx_path}...")

torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)

print(f"[OK] Successfully exported PyTorch model to ONNX: {onnx_path}")
