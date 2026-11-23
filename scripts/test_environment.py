"""Run the AnimalCLEF CUDA smoke tests and compare FP32 with FP16 AMP."""

import importlib
import math
import statistics
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.checkpoint import checkpoint


def train_and_measure(model, initial_state, data, *, amp):
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024.0)
    expected_dtype = torch.float16 if amp else torch.float32
    timings = []
    losses = []

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for step in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        scale_before = scaler.get_scale()
        start.record()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            output = model(data)
            loss = output.float().square().mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        end.record()
        end.synchronize()

        assert output.dtype == expected_dtype, f"Unexpected output dtype: {output.dtype}"
        assert torch.isfinite(output).all().item(), f"Non-finite output at step {step}"
        loss_value = loss.item()
        assert math.isfinite(loss_value), f"Non-finite loss at step {step}"
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(parameter.grad).all().item(), f"Non-finite gradient for {name}"
            assert torch.isfinite(parameter).all().item(), f"Non-finite parameter {name}"
        assert scaler.get_scale() >= scale_before, f"AMP skipped optimizer step {step}"
        losses.append(loss_value)
        if step >= 2:
            timings.append(start.elapsed_time(end))
        del output, loss

    assert not torch.equal(model[0].weight, initial_state["0.weight"]), "Weights did not update"
    return statistics.median(timings), torch.cuda.max_memory_allocated(), losses


def check_accumulation_checkpoint_and_cache(model, data):
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    optimizer.zero_grad(set_to_none=True)
    for micro_batch in data[:2].split(1):
        with torch.autocast("cuda", dtype=torch.float16):
            output = checkpoint(model, micro_batch, use_reentrant=False)
            loss = output.float().square().mean() / 2
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
    before = model[0].weight.detach().clone()
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(model[0].weight, before), "Accumulated update did not change weights"

    features = output.detach().float().mean(dim=(2, 3)).cpu().numpy()
    with tempfile.TemporaryDirectory() as directory:
        cache_path = Path(directory) / "features.h5"
        with h5py.File(cache_path, "w") as cache:
            cache.create_dataset("features", data=features)
        with h5py.File(cache_path, "r") as cache:
            np.testing.assert_array_equal(cache["features"][:], features)
    print("Small batch, AMP gradient accumulation, checkpointing, and HDF5 cache: PASS")


def main():
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("CUDA Runtime:", torch.version.cuda)
    print("NumPy:", np.__version__)
    print("CUDA available:", torch.cuda.is_available())
    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.__version__ == "2.5.1+cu121"
    assert torchvision.__version__ == "0.20.1+cu121"
    assert torch.version.cuda == "12.1"
    assert np.__version__ == "1.26.4"

    device = torch.device("cuda", 0)
    properties = torch.cuda.get_device_properties(device)
    print("GPU:", properties.name)
    print("GPU memory:", f"{properties.total_memory / 1024**3:.2f} GiB")
    print("Compute Capability:", torch.cuda.get_device_capability(device))
    print("CUDA architectures:", torch.cuda.get_arch_list())
    print("cuDNN:", torch.backends.cudnn.version())
    assert torch.backends.cudnn.is_available(), "cuDNN unavailable"

    torch.manual_seed(2026)
    torch.cuda.reset_peak_memory_stats()
    matrix = torch.randn(2048, 2048, device=device)
    product = matrix @ matrix
    assert product.dtype == torch.float32 and torch.isfinite(product).all().item()
    reference = matrix[:8, :].cpu().double() @ matrix[:, :8].cpu().double()
    torch.testing.assert_close(product[:8, :8].cpu().double(), reference, rtol=1e-4, atol=2e-4)
    print("FP32 CUDA matrix multiplication: PASS")
    peak = torch.cuda.max_memory_allocated()
    del matrix, product

    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1),
    ).to(device)
    initial_state = {name: value.clone() for name, value in model.state_dict().items()}
    data = torch.randn(4, 3, 384, 384, device=device)
    fp32_ms, fp32_peak, fp32_losses = train_and_measure(model, initial_state, data, amp=False)
    model.zero_grad(set_to_none=True)
    fp16_ms, fp16_peak, fp16_losses = train_and_measure(model, initial_state, data, amp=True)
    peak = max(peak, fp32_peak, fp16_peak)
    relative_error = max(
        abs(amp - full) / max(abs(full), 1e-12) for full, amp in zip(fp32_losses, fp16_losses)
    )
    assert relative_error < 0.02, f"FP16 loss diverged from FP32: {relative_error:.2%}"
    print("FP16 AMP forward, backward, and optimizer updates: PASS")
    print(f"FP32 training: {fp32_ms:.2f} ms/step, {fp32_peak / 1024**2:.2f} MiB peak allocated")
    print(f"FP16 AMP training: {fp16_ms:.2f} ms/step, {fp16_peak / 1024**2:.2f} MiB peak allocated")
    print(f"Maximum relative loss difference (FP16 AMP vs. FP32): {relative_error:.4%}")

    boxes = torch.tensor(
        [[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300]],
        dtype=torch.float32,
        device=device,
    )
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    kept = torchvision.ops.nms(boxes, scores, 0.5)
    assert kept.is_cuda and kept.tolist() == [0, 2], f"Unexpected CUDA NMS result: {kept}"
    print("Torchvision CUDA NMS: PASS, kept", kept.tolist())
    check_accumulation_checkpoint_and_cache(model, data)

    for module in (
        "scipy", "pandas", "sklearn", "skimage", "PIL", "cv2", "matplotlib",
        "tqdm", "yaml", "tensorboard", "timm", "safetensors",
    ):
        importlib.import_module(module)
    print("Base dependency imports: PASS")
    peak = max(peak, torch.cuda.max_memory_allocated())
    print(f"Overall peak GPU memory allocated by PyTorch: {peak / 1024**2:.2f} MiB")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
