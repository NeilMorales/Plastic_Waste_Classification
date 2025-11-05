"""
Model Export Module (PyTorch Version)
Exports model to:
 ✅ ONNX
 ✅ TorchScript (.pt)
"""

import os
import torch
from utils import load_config
from model_builder import build_model


def export_to_onnx(model, save_path, input_size=(1, 3, 224, 224)):
    """
    Export trained PyTorch model to ONNX format
    """

    print("\n" + "=" * 70)
    print("EXPORTING MODEL TO ONNX FORMAT")
    print("=" * 70)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    dummy_input = torch.randn(*input_size)

    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=12,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    file_size = os.path.getsize(save_path) / (1024 * 1024)
    print(f"✅ ONNX model saved at: {save_path} ({file_size:.2f} MB)\n")

    return save_path


def export_to_torchscript(model, save_path, input_size=(1, 3, 224, 224)):
    """
    Export trained PyTorch model to TorchScript
    """

    print("\n" + "=" * 70)
    print("EXPORTING MODEL TO TORCHSCRIPT FORMAT")
    print("=" * 70)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    dummy_input = torch.randn(*input_size)
    traced_script_module = torch.jit.trace(model, dummy_input)

    traced_script_module.save(save_path)

    file_size = os.path.getsize(save_path) / (1024 * 1024)
    print(f"✅ TorchScript model saved at: {save_path} ({file_size:.2f} MB)\n")

    return save_path


def export_models(config_path="config/config.yaml", model_path=None):
    """
    Export trained PyTorch model into ONNX & TorchScript
    """

    config = load_config(config_path)

    model_path = model_path or config["paths"]["final_model"]
    img_height = config["preprocessing"]["img_height"]
    img_width = config["preprocessing"]["img_width"]

    print(f"\nLoading trained model: {model_path}")

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        num_classes=config["dataset"]["num_classes"],
        pretrained=False,
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    save_dir = config["paths"]["deployment_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # EXPORT: TorchScript
    torchscript_path = os.path.join(save_dir, "model_scripted.pt")
    export_to_torchscript(model, torchscript_path, (1, 3, img_height, img_width))

    # EXPORT: ONNX
    onnx_path = os.path.join(save_dir, "model.onnx")
    export_to_onnx(model, onnx_path, (1, 3, img_height, img_width))

    print("\n" + "=" * 70)
    print("✅ EXPORT COMPLETE — FILES GENERATED")
    print("=" * 70)
    print(f"TorchScript (.pt)  →  {torchscript_path}")
    print(f"ONNX (.onnx)       →  {onnx_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export PyTorch Plastic Classifier Model")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--model", type=str, default=None)

    args = parser.parse_args()
    export_models(args.config, args.model)
