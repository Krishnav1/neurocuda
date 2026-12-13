"""
Regression coverage for scripts/experiments/loihi_fixedpoint_cifar.py on synthetic data.

The script is run as written, in a subprocess, with a stand-in torchvision
(tests/fixtures/fake_torchvision) that serves deterministic random CIFAR-shaped
tensors, a random-weight checkpoint of the script's CNN, and NEUROCUDA_DEVICE=cpu.
This exercises the script's control flow only. It says nothing about CIFAR-10
accuracy or Loihi 2 fidelity.

Defects:
  * `tot` was reset before the Loihi evaluation loop but never incremented, so the
    accuracy line divided by zero. Fixed in NC-01C+D (isolated one-line change).
  * Still open (pre-existing; not fixed here because the owner asked for an isolated
    fix): (a) quantize_weight() reshapes the per-channel scale to 4-D, so the 2-D FC
    weight becomes 4-D and F.linear raises at the Loihi FC layer; (b) the FC bias is
    passed as int64 to a float F.linear. The run therefore cannot complete yet;
    test_script_completes is a strict xfail until both are fixed. With (a) and (b)
    patched in a scratch copy only, the baseline script stops with ZeroDivisionError
    and the fixed script completes (NC-01C+D review package).
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "experiments" / "loihi_fixedpoint_cifar.py"
FAKE_TV = Path(__file__).resolve().parent / "fixtures" / "fake_torchvision"


class _ScriptCNN(nn.Module):
    """Same parameter names/shapes as the script's CNN (state_dict compatible)."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(64)
        self.c2 = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(128)
        self.c3 = nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False)
        self.b3 = nn.BatchNorm2d(256)
        self.fc = nn.Linear(256, 10)


@pytest.fixture(scope="module")
def script_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cifar_fixedpoint")
    torch.manual_seed(0)
    ckpt = tmp / "ckpt.pt"
    torch.save(_ScriptCNN().state_dict(), ckpt)
    env = dict(os.environ, NEUROCUDA_DEVICE="cpu",
               PYTHONPATH=os.pathsep.join([str(FAKE_TV), str(REPO)]))
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(tmp), "--checkpoint", str(ckpt)],
        cwd=tmp, env=env, capture_output=True, text=True, timeout=600,
    )


def test_tot_is_incremented_in_loihi_loop():
    src = SCRIPT.read_text()
    loop_src = src.split("cor_loihi, tot = 0, 0", 1)[1].split("loihi_acc = ", 1)[0]
    loop_tree = ast.parse("if True:\n" + "\n".join("    " + ln for ln in loop_src.splitlines()))
    incs = [n for n in ast.walk(loop_tree)
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == "tot"]
    assert incs, "tot must be incremented inside the Loihi evaluation loop"


def test_script_does_not_divide_by_zero(script_run):
    assert "ZeroDivisionError" not in script_run.stderr, script_run.stderr[-2000:]
    assert "Float32 SNN:" in script_run.stdout, script_run.stdout[-2000:] + script_run.stderr[-2000:]


@pytest.mark.xfail(strict=True, reason="Open pre-existing defects: quantize_weight() turns the 2-D FC "
                   "weight into a 4-D tensor, and the FC bias is int64; F.linear raises.")
def test_script_completes(script_run):
    assert script_run.returncode == 0, script_run.stderr[-2000:]
    assert "Loihi 8-bit:" in script_run.stdout
