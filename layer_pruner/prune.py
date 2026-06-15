"""Execute layer pruning via llama-quantize."""
import subprocess
import shutil
from pathlib import Path


def find_llama_quantize() -> str:
    """Find the llama-quantize binary."""
    path = shutil.which("llama-quantize")
    if not path:
        raise RuntimeError(
            "llama-quantize not found in PATH. "
            "Install llama.cpp: brew install llama.cpp"
        )
    return path


def prune_layers(
    input_path: str | Path,
    output_path: str | Path,
    layers: list[int],
    quant_type: str = "Q8_0",
    dry_run: bool = False,
) -> subprocess.CompletedProcess:
    """Prune layers from a GGUF model.

    Args:
        input_path: path to input GGUF file
        output_path: path for pruned output GGUF
        layers: list of layer indices to remove
        quant_type: output quantization type (default Q8_0 to match input)
        dry_run: if True, only print the command without executing

    Returns:
        CompletedProcess from the subprocess run
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input model not found: {input_path}")

    if not layers:
        raise ValueError("No layers specified for pruning")

    layers_str = ",".join(str(i) for i in sorted(layers))
    llama_quantize = find_llama_quantize()

    cmd = [
        llama_quantize,
        "--prune-layers", layers_str,
        str(input_path),
        str(output_path),
        quant_type,
    ]

    cmd_str = " ".join(cmd)

    if dry_run:
        print(f"[DRY RUN] {cmd_str}")
        return subprocess.CompletedProcess(cmd, 0)

    print(f"Pruning layers {layers_str} from {input_path.name}...")
    print(f"Command: {cmd_str}")
    print()

    result = subprocess.run(cmd, check=False)
    if result.returncode == 0:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"\nPruned model saved to: {output_path} ({size_mb:.0f} MB)")
    else:
        print(f"\nPruning failed with exit code {result.returncode}")
        if result.stderr:
            print(result.stderr)

    return result
