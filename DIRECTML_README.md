# PyTorch DirectML on Windows

Reusable notes for running PyTorch inference on an AMD (or other DirectX 12) GPU with DirectML.

## Environment

Use a dedicated virtual environment. The `torch-directml` package currently requires PyTorch 2.4.1 and torchvision 0.19.1; it will replace other PyTorch versions in that environment. Check the package's current requirements before reusing this version pin in a future project.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

For a project whose `requirements.txt` is compatible with PyTorch 2.4.1, create an optional `requirements-directml.txt`:

```text
-r requirements.txt
torch-directml==0.2.5.dev240914
```

Then install it into the venv:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-directml.txt
```

The package is a preview and its operator coverage is incomplete. Install an up-to-date GPU driver and use a Windows version supported by [Microsoft's DirectML guide](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows).

## Minimal smoke test

```powershell
.\.venv\Scripts\python.exe -c "import torch, torch_directml; d=torch_directml.device(); a=torch.tensor([1]).to(d); b=torch.tensor([2]).to(d); print(torch_directml.device_name(0), (a+b).item())"
```

The result should include the GPU name and `3`.

## Use DirectML in a script

```python
import torch_directml

device = torch_directml.device()
model = model.to(device)
inputs = inputs.to(device)
```

For inference, use `torch.no_grad()` rather than `torch.inference_mode()`. With the tested DirectML package, `inference_mode()` can fail in PyTorch operators with `RuntimeError: Cannot set version_counter for inference tensor`.

The tested `torch-directml` package does not expose `torch_directml.synchronize()`. To wait for queued GPU work when measuring time, read a scalar back to the CPU:

```python
torch.tensor(0, device=device).item()
```

`torch_directml.device_name(0)` may include a trailing null character; use `.rstrip("\x00")` when saving or displaying it.

## Run and verify

If a script accepts a device option, add `directml` as a choice and pass the `torch_directml.device()` object to tensor creation and `model.to()`. Run a small end-to-end check before a full experiment:

```powershell
.\.venv\Scripts\python.exe run.py --quick --device directml --output results/dml-quick
```

Choose a new output directory for each run. A quick check verifies execution only; it is not a final experiment.

## Troubleshooting

- **`torch.cuda.is_available()` is false:** expected for DirectML; it is not CUDA. Select DirectML explicitly or add it to the script's `auto` selection.
- **`Cannot set version_counter for inference tensor`:** replace inference-mode contexts/decorators with `torch.no_grad()`.
- **OpenMP reports both `libomp.dll` and `libiomp5md.dll`:** use a clean venv and avoid mixing packages from Conda base and another Python installation. Do not use `KMP_DUPLICATE_LIB_OK=TRUE` as a workaround.
- **Unsupported operator or device errors:** DirectML has incomplete operator coverage. Try a smaller model or move only unsupported operations to CPU if practical; don't silently claim the whole model is GPU-accelerated.
