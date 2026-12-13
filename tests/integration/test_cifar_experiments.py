"""
Integration tests: run the CIFAR-10 experiment scripts in scripts/experiments/.

They need resources that are not in the repository, so they run only when these are set:
  NEUROCUDA_DATA_DIR    CIFAR-10 root in torchvision layout
  NEUROCUDA_CHECKPOINT  trained ANN state_dict (cnn_stride2_best.pt; not in the repository)
  CUDA (or NEUROCUDA_DEVICE) for the fixed-point experiment

Otherwise they are skipped and the reason is shown in the pytest summary (-ra).

Known defect: loihi_fixedpoint_cifar.py resets ``tot`` before its fixed-point loop and never
increments it, so it raises ZeroDivisionError when it computes the 8-bit accuracy. With
resources present, that test fails until the script is fixed (NC-01C+D).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "scripts" / "experiments"
DATA_DIR = os.environ.get("NEUROCUDA_DATA_DIR")
CHECKPOINT = os.environ.get("NEUROCUDA_CHECKPOINT")

needs_resources = pytest.mark.skipif(
    not (DATA_DIR and CHECKPOINT and Path(DATA_DIR).is_dir() and Path(CHECKPOINT).is_file()),
    reason="needs NEUROCUDA_DATA_DIR (CIFAR-10) and NEUROCUDA_CHECKPOINT (trained ANN); not set or not found",
)


def _run(script):
    proc = subprocess.run(
        [sys.executable, str(EXPERIMENTS / script), "--data-dir", DATA_DIR, "--checkpoint", CHECKPOINT],
        cwd=ROOT, capture_output=True, text=True, timeout=3 * 3600,
    )
    assert proc.returncode == 0, f"{script} exited {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


@pytest.mark.dataset
@pytest.mark.checkpoint
@needs_resources
def test_compiler_multibackend_cifar():
    _run("compiler_multibackend_cifar.py")


@pytest.mark.dataset
@pytest.mark.checkpoint
@pytest.mark.gpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() or os.environ.get("NEUROCUDA_DEVICE")),
    reason="written for CUDA; set NEUROCUDA_DEVICE to run elsewhere",
)
@needs_resources
def test_loihi_fixedpoint_cifar():
    _run("loihi_fixedpoint_cifar.py")
