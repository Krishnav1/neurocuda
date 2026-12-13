"""
NeuroCUDA Converter — ANN→SNN Conversion Pipeline (production).

Two-stage pipeline (proven June 2026):
  1. QCFS calibration: learn per-layer thresholds
  2. IF replace + BPTT fine-tune: adapt weights to binary spikes

Results:
  - ResNet-18 CIFAR-10:  94.5% ANN → 94.5% SNN (0.95% gap, direct replace)
  - NMNIST shallow CNN:  99.4% ANN → 99.2% SNN (0.21% gap, with BPTT FT)
  - CartPole DQN:        100% ANN → 87% SNN (weight transfer + BPTT FT)

API:
    from neurocuda import convert
    snn, stats = convert(ann_model, train_loader, val_loader=val_loader)
"""
import copy
import torch
import torch.nn as nn

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from .models import QCFS, IFNeuron, LIFNeuron, reset_spiking, surrogate_spike
from .temporal import run_snn
from .contract import UnsupportedOperationError, check_convertible, assert_structure_preserved

DEFAULT_CONVERT_T = 16


# ========================================================================
# Architecture Detection
# ========================================================================

def _has_residuals(model):
    """Detect residual/skip connections."""
    for m in model.modules():
        if hasattr(m, 'shortcut') and m.shortcut is not None:
            sc = m.shortcut
            if isinstance(sc, (nn.Sequential, nn.Conv2d)):
                return True
    return False


def _model_depth(model):
    return sum(1 for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear)))


def _detect_strategy(model):
    residual = _has_residuals(model)
    depth = _model_depth(model)
    if residual and depth >= 8:
        return "qcfs_direct"   # Direct replace works on deep residual
    return "qcfs_if_ft"        # Fine-tune needed for everything else


# ========================================================================
# Activation Replacement
# ========================================================================

def _replace_activations(model, old_types, new_factory):
    """Replace all activations matching old_types with new_factory()."""
    replaced = 0
    for parent_mod in list(model.modules()):
        for name, child in list(parent_mod.named_children()):
            if isinstance(child, old_types):
                setattr(parent_mod, name, new_factory())
                replaced += 1
    return replaced


def _replace_activations_cs(model, old_types, new_factory):
    """Replace activations with channel-wise variants.

    Detects output channels from the preceding Conv2d/Linear layer and
    passes num_channels to new_factory(num_channels=C).
    Falls back to new_factory() if channel count can't be determined.
    """
    replaced = 0
    for parent_mod in list(model.modules()):
        children = list(parent_mod.named_children())
        for i, (name, child) in enumerate(children):
            if not isinstance(child, old_types):
                continue
            # Find preceding layer's output channels
            num_ch = None
            for j in range(i - 1, -1, -1):
                prev = children[j][1]
                if isinstance(prev, nn.Conv2d):
                    num_ch = prev.out_channels
                    break
                elif isinstance(prev, nn.Linear):
                    num_ch = prev.out_features
                    break
                elif isinstance(prev, nn.BatchNorm2d):
                    num_ch = prev.num_features
                    break
            if num_ch is not None:
                setattr(parent_mod, name, new_factory(num_ch))
            else:
                setattr(parent_mod, name, new_factory())
            replaced += 1
    return replaced


# ========================================================================
# BN Folding
# ========================================================================

def _fold_batchnorms(model):
    """Fold BatchNorm2d into preceding Conv2d. BN → Identity."""
    folded = 0
    for parent_mod in list(model.modules()):
        children = list(parent_mod.named_children())
        for i in range(len(children) - 1):
            c_mod, n_mod = children[i][1], children[i + 1][1]
            if isinstance(c_mod, nn.Conv2d) and isinstance(n_mod, nn.BatchNorm2d):
                conv, bn = c_mod, n_mod
                w = conv.weight
                gamma, beta = bn.weight, bn.bias
                rm, rv, eps = bn.running_mean, bn.running_var, bn.eps
                std = torch.sqrt(rv + eps)
                scale = (gamma / std) if gamma is not None else (1.0 / std)
                fused_w = w * scale.reshape(-1, 1, 1, 1)
                b_conv = conv.bias if conv.bias is not None else torch.zeros(
                    conv.out_channels, device=w.device)
                fused_b = (beta + (b_conv - rm) * gamma / std) if (
                    gamma is not None and beta is not None) else (b_conv - rm / std)
                with torch.no_grad():
                    conv.weight.copy_(fused_w)
                    if conv.bias is not None: conv.bias.copy_(fused_b)
                    else: conv.bias = nn.Parameter(fused_b)
                setattr(parent_mod, children[i + 1][0], nn.Identity())
                folded += 1
    return folded


# ========================================================================
# Temporal Forward Helpers
# ========================================================================

def _forward_temporal(model, data, average=True):
    """Forward a stateless model on 5D temporal data.

    Handles BOTH model types:
      A) 4D-native models: model expects (B,C,H,W) — reshape B*T → batch dim.
      B) 5D-native models: model expects (B,T,C,H,W) and does its own
         temporal averaging — pass through directly.
    Returns (B, ...) if average=True, else (B*T, ...).
    """
    B, T = data.size(0), data.size(1)

    # Auto-detect model type on first sample (no wasted forward — reuse result)
    try:
        test_in = data[:, 0, :, :, :]  # 4D-native attempt
        out_test = model(test_in)
        _is_4d = True
    except (ValueError, RuntimeError):
        # 5D-native: model expects (B,T,C,H,W)
        out_test = model(data)
        out = out_test  # Model already did temporal averaging internally
        return out if average else out_test

    # 4D-native path
    flat = data.view(B * T, *data.shape[2:])     # (B*T, C, H, W)
    out_flat = model(flat)
    if not average:
        return out_flat
    # Reshape back: (B*T, N) → (B, T, N) → mean over T → (B, N)
    out = out_flat.view(B, T, *out_flat.shape[1:])
    return out.mean(dim=1)


def _forward_spiking(model, data, average=True):
    """Forward a stateful spiking model on 5D temporal data.

    Handles BOTH model types:
      A) 4D-native models: model expects (B,C,H,W) — loop over T with 4D slices.
      B) 5D-native models: model expects (B,T,C,H,W) and does own reshaping —
         loop over T with 5D slices (T=1 per call) so IF state accumulates
         correctly per-frame instead of leaking across timesteps.

    Returns (B, ...) with output summed or averaged over T.
    """
    B, T = data.size(0), data.size(1)

    # Auto-detect model type on t=0 (reuse result — no wasted forward)
    try:
        out_0 = model(data[:, 0, :, :, :])             # 4D-native
        _is_4d = True
    except (ValueError, RuntimeError):
        out_0 = model(data[:, 0:1, :, :, :])           # 5D-native (T=1)
        _is_4d = False

    out_sum = torch.zeros(B, *out_0.shape[1:],
                          device=data.device, dtype=out_0.dtype)
    out_sum = out_sum + out_0

    # Remaining frames
    for t in range(1, T):
        if _is_4d:
            out_t = model(data[:, t, :, :, :])         # (B, C, H, W)
        else:
            out_t = model(data[:, t:t+1, :, :, :])     # (B, 1, C, H, W)
        out_sum = out_sum + out_t

    return out_sum / T if average else out_sum


# ========================================================================
# QCFS Fine-Tuning
# ========================================================================

def _fine_tune_qcfs(qcfs_model, train_loader, val_loader, epochs,
                    lr_weight, lr_lambda, device, verbose):
    criterion = nn.CrossEntropyLoss()
    lambda_p = [p for n, p in qcfs_model.named_parameters()
                if 'thresh' in n and p.requires_grad]
    weight_p = [p for n, p in qcfs_model.named_parameters()
                if 'thresh' not in n and p.requires_grad]

    opt = torch.optim.AdamW([{"params": weight_p, "lr": lr_weight},
                              {"params": lambda_p, "lr": lr_lambda}],
                            weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = 0.0, None
    temporal_5d = None  # Detect on first batch

    for epoch in range(epochs):
        qcfs_model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            opt.zero_grad()
            if data.dim() == 5:
                temporal_5d = True
                out = _forward_temporal(qcfs_model, data, average=True)
            else:
                temporal_5d = False
                out = qcfs_model(data)
            loss = criterion(out, target)
            loss.backward(); opt.step()

        if val_loader is not None:
            qcfs_model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(device), target.to(device)
                    if data.dim() == 5:
                        out = _forward_temporal(qcfs_model, data, average=True)
                    else:
                        out = qcfs_model(data)
                    correct += (out.argmax(1) == target).sum().item()
                    total += data.size(0)
            acc = 100.0 * correct / total
            sched.step()
            if acc > best_acc: best_acc = acc; best_state = copy.deepcopy(qcfs_model.state_dict())
            if verbose:
                lams = []
                for m in qcfs_model.modules():
                    if isinstance(m, QCFS):
                        t = m.thresh.abs()
                        if t.numel() == 1:
                            lams.append(f"{t.item():.3f}")
                        else:
                            lams.append(f"[{t.mean().item():.2f}]")
                print(f"  [QCFS {epoch+1}/{epochs}] Acc={acc:.2f}% λ=[{', '.join(lams)}]"
                      f"{' (5D temporal)' if temporal_5d else ''}")
        else:
            sched.step(); best_state = copy.deepcopy(qcfs_model.state_dict())

    if best_state: qcfs_model.load_state_dict(best_state)
    return qcfs_model, best_acc


# ========================================================================
# IF Evaluation & Fine-Tuning
# ========================================================================

def _snn_forward(if_model, data, T, encoding, grad):
    """One sequence through a stateful IF model.

    5-D data (B, T_data, C, H, W) is genuine temporal input and is run frame by
    frame with the existing 4-D/5-D-native handling (state reset first).
    Static data (2-D/4-D) runs for exactly T steps via neurocuda.temporal.run_snn.
    """
    if data.dim() == 5:
        reset_spiking(if_model)
        return _forward_spiking(if_model, data, average=True)
    return run_snn(if_model, data, T, encoding=encoding, grad=grad).output


def _eval_if(if_model, loader, device, T=DEFAULT_CONVERT_T, encoding="analog"):
    """Accuracy of a stateful IF model; static data runs for exactly T steps."""
    if_model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            out = _snn_forward(if_model, data, T, encoding, grad=False)
            correct += (out.argmax(1) == target).sum().item()
            total += data.size(0)
    reset_spiking(if_model)
    return 100.0 * correct / total


def evaluate_converted(snn_model, loader, *, T=DEFAULT_CONVERT_T, encoding="analog", device=None):
    """Accuracy (%) of a converted SNN, measured exactly as convert() measures
    validation accuracy: static (2-D/4-D) data runs for T steps with the given
    encoding, 5-D data uses its own frames; state is reset per batch.

    Intended for the single final test-set measurement after convert(); it does
    no selection or training.
    """
    if device is None:
        device = next(snn_model.parameters()).device
    return _eval_if(snn_model, loader, device, T=T, encoding=encoding)


def _fine_tune_if(if_model, train_loader, val_loader, epochs,
                  lr, device, verbose, T=DEFAULT_CONVERT_T, encoding="analog"):
    """Fine-tune IF model with BPTT over T steps (static data) or the frames (5-D data)."""
    criterion = nn.CrossEntropyLoss()
    trainable = [p for n, p in if_model.named_parameters() if 'thresh' not in n]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = 0.0, None
    temporal_5d = None  # Detect on first batch

    for epoch in range(epochs):
        if_model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            opt.zero_grad()
            temporal_5d = data.dim() == 5
            out = _snn_forward(if_model, data, T, encoding, grad=True)
            loss = criterion(out, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(if_model.parameters(), 1.0)
            opt.step()
            reset_spiking(if_model)  # drop state and graph before the next batch

        if val_loader is not None:
            acc = _eval_if(if_model, val_loader, device, T, encoding)
            sched.step()
            if acc > best_acc: best_acc = acc; best_state = copy.deepcopy(if_model.state_dict())
            if verbose: print(f"  [IF FT {epoch+1}/{epochs}] Acc={acc:.2f}%"
                              f"{' (5D temporal)' if temporal_5d else ''}")
        else:
            sched.step(); best_state = copy.deepcopy(if_model.state_dict())

    if best_state: if_model.load_state_dict(best_state)
    return if_model, best_acc


# ========================================================================
# Main API
# ========================================================================

def convert(ann_model, train_loader, *legacy_positional, val_loader=None,
            qcfs_epochs=5, if_epochs=5, strategy="auto",
            channel_wise=True, device=None, verbose=True,
            T=DEFAULT_CONVERT_T, encoding="analog", example_input=None,
            qcfs_lr=1e-3, qcfs_lambda_lr=5e-2, if_lr=3e-3, qcfs_L=8, test_loader=None):
    """Convert a trained ANN to a spiking neural network.

    Two-stage pipeline:
      1. QCFS calibration (learns per-layer thresholds)
      2. IF replace + surrogate-gradient BPTT fine-tune (adapts weights)

    Only ``ann_model`` and ``train_loader`` are positional; every other argument
    is keyword-only. (The old signature took ``test_loader`` as the third
    positional argument; such calls are rejected, never reinterpreted.)

    Args:
        ann_model: Trained PyTorch model with ReLU activations
        train_loader: DataLoader for training data
        val_loader: Optional validation DataLoader (keyword-only). Used only to select the best
           QCFS and IF epochs. Must be disjoint from the training data; never
           pass the final test set (evaluate it once, separately, with
           neurocuda.evaluation.evaluate()).
        qcfs_epochs: QCFS calibration epochs (5)
        if_epochs: IF fine-tuning epochs (5)
        strategy: "auto" | "qcfs_if_ft" | "qcfs_direct"
        channel_wise: Use per-channel thresholds (CS-QCFS). Default True.
                      Improves accuracy on models with diverse channel activation ranges.
        device: torch device
        verbose: Print progress
        T: Timesteps for IF fine-tuning and evaluation on static (2-D/4-D) data.
           5-D temporal data uses its own frame count. Default 16.
        encoding: Static input encoding for the IF stages: "analog" (constant
           current) or "rate" (deterministic rate code, inputs in [0, 1]).
           See neurocuda.temporal.
        example_input: Optional input batch for the operation-contract probe;
           default: the first two samples of train_loader.dataset.
        qcfs_lr: QCFS-stage learning rate for weights (default 1e-3).
        qcfs_lambda_lr: QCFS-stage learning rate for the thresholds lambda
           (default 5e-2; 0 freezes them).
        if_lr: IF fine-tuning learning rate for weights (default 3e-3). IF
           thresholds stay fixed during IF fine-tuning.
        qcfs_L: QCFS quantisation levels L (default 8).

    Raises:
        TypeError: a third positional argument was given (legacy positional
           test_loader / qcfs_epochs ...), or test_loader was given. It used to select checkpoints on test
           data and has been removed; pass validation data as val_loader.
        UnsupportedOperationError: the model is outside the conversion contract
           (neurocuda.contract): unsupported modules, shared or functional
           activations, non-foldable BatchNorm.

    Returns:
        snn_model: Converted SNN (IF neurons, stateful, binary spikes)
        stats: dict with strategy, selection rule, T, encoding, learning rates,
               thresholds / thresholds_by_layer, and validation accuracies
               (qcfs_val_accuracy, if_val_accuracy; legacy aliases qcfs_accuracy,
               if_accuracy), or None without val_loader.
    """
    if legacy_positional:
        raise TypeError(
            f"convert() takes exactly 2 positional arguments (ann_model, train_loader) but "
            f"{2 + len(legacy_positional)} were given. The old third positional argument was "
            "test_loader, which selected checkpoints on test data; it is not accepted and is "
            "never reinterpreted as validation data. Pass a validation loader that is disjoint "
            "from both training and test data as val_loader=..., pass every other option by "
            "keyword, and evaluate the test set once, separately "
            "(neurocuda.converter.evaluate_converted or neurocuda.evaluation.evaluate).")
    if test_loader is not None:
        raise TypeError(
            "convert(test_loader=...) was removed: it selected checkpoints on test data. "
            "Pass validation data as val_loader and evaluate the test set once, separately "
            "(neurocuda.evaluation.evaluate).")
    if device is None: device = _device
    if strategy == "auto": strategy = _detect_strategy(ann_model)

    if verbose:
        cs_label = "CS-" if channel_wise else ""
        print(f"neurocuda.convert: strategy={cs_label}{strategy}, "
              f"qcfs_ep={qcfs_epochs}, if_ep={if_epochs}")

    stats = {"strategy": strategy, "channel_wise": channel_wise, "T": T, "encoding": encoding,
             "selection": "validation" if val_loader is not None else "last epoch (no val_loader)",
             "learning_rates": {"qcfs": qcfs_lr, "qcfs_lambda": qcfs_lambda_lr, "if": if_lr}, "qcfs_L": qcfs_L,
             "qcfs_accuracy": None, "if_accuracy": None, "thresholds": []}

    ann_model = ann_model.to(device)
    probe = _check_contract(ann_model, _example_input(train_loader, example_input, device))
    stats["contract"] = {"leaf_calls": dict(probe["counts"])}

    # --- Stage 1: QCFS calibration ---
    if verbose:
        cs_label = "CS-" if channel_wise else ""
        print(f"[1/3] {cs_label}QCFS calibration...")

    qcfs_model = copy.deepcopy(ann_model)
    if channel_wise:
        n = _replace_activations_cs(qcfs_model, (nn.ReLU,),
                                     lambda num_channels: QCFS(
                                         L=qcfs_L, thresh_init=2.0,
                                         num_channels=num_channels))
    else:
        n = _replace_activations(qcfs_model, (nn.ReLU,),
                                 lambda: QCFS(L=qcfs_L, thresh_init=2.0))
    if verbose: print(f"  Replaced {n} activations → QCFS"
                      f"{' (per-channel)' if channel_wise else ' (per-layer)'}")

    qcfs_model = qcfs_model.to(device)  # Move new QCFS params to correct device

    qcfs_model, qcfs_acc = _fine_tune_qcfs(
        qcfs_model, train_loader, val_loader, qcfs_epochs,
        lr_weight=qcfs_lr, lr_lambda=qcfs_lambda_lr, device=device, verbose=verbose)
    stats["qcfs_accuracy"] = stats["qcfs_val_accuracy"] = qcfs_acc if val_loader is not None else None

    # Thresholds by layer name (effective QCFS clip point |lambda| + 1e-4)
    stats["thresholds_by_layer"] = {
        name: (m.effective_threshold().tolist() if m.thresh.numel() > 1 else m.effective_threshold().item())
        for name, m in qcfs_model.named_modules() if isinstance(m, QCFS)}
    stats["thresholds"] = list(stats["thresholds_by_layer"].values())

    if strategy == "qcfs_direct":
        # Direct QCFS→IF replace (no fine-tune), for deep residual models
        if verbose: print("[2/3] Direct QCFS→IF replace (no fine-tune)...")
        if_model = copy.deepcopy(qcfs_model)
        _fold_batchnorms(if_model)
        _transfer_qcfs_to_if(if_model)
        assert_structure_preserved(ann_model, if_model)
        if_model = if_model.to(device)  # Move new IF params to correct device
        if_model.eval()
        if val_loader is not None:
            stats["if_accuracy"] = stats["if_val_accuracy"] = _eval_if(if_model, val_loader, device, T, encoding)
        return if_model, stats

    # --- Stage 2: Build IF model ---
    if verbose: print("[2/3] IF model build (fold BN, QCFS→IF)...")
    if_model = copy.deepcopy(qcfs_model)
    n_folded = _fold_batchnorms(if_model)
    if verbose: print(f"  Folded {n_folded} Conv→BN pairs")
    _transfer_qcfs_to_if(if_model)
    assert_structure_preserved(ann_model, if_model)
    if_model = if_model.to(device)  # Move new IF params to correct device

    # --- Stage 3: IF fine-tune ---
    if verbose: print("[3/3] IF fine-tune (BPTT + surrogate gradient)...")
    if_model, if_acc = _fine_tune_if(
        if_model, train_loader, val_loader, if_epochs,
        lr=if_lr, device=device, verbose=verbose, T=T, encoding=encoding)
    stats["if_accuracy"] = stats["if_val_accuracy"] = if_acc if val_loader is not None else None

    if_model.eval()
    return if_model, stats


def _transfer_qcfs_to_if(model, thresholds=None, channel_wise=None):
    """Replace every QCFS with an IFNeuron carrying that same module's threshold.

    The mapping is by module name (stable layer identity): the IF neuron that
    replaces ``feat.1`` gets the effective threshold of the QCFS at ``feat.1``
    (|lambda| + 1e-4, the clip point the QCFS activation uses). Per-channel
    QCFS becomes a per-channel IF neuron. ``thresholds`` and ``channel_wise``
    are accepted for backward compatibility and ignored: they were the source
    of the order-dependent mismatch (NC-00 P5).

    Returns {module name: threshold (float or list)}.
    """
    mapping = {}
    for name, child in list(model.named_modules()):
        if not isinstance(child, QCFS):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        thr = child.effective_threshold()
        new_if = IFNeuron(thresh=1.0, alpha=2.0, num_channels=child.num_channels)
        # Keep the QCFS dtype and value exactly (no round trip through a Python float).
        new_if.register_buffer("thresh", thr.clone().reshape(new_if.thresh.shape))
        setattr(parent, attr, new_if)
        mapping[name] = thr.tolist() if thr.numel() > 1 else thr.item()
    return mapping


def _example_input(train_loader, example_input, device):
    """Two training samples for the contract probe, without consuming loader RNG."""
    if example_input is not None:
        return example_input.to(device)
    ds = getattr(train_loader, "dataset", None)
    if ds is not None and len(ds) > 0:
        xs = [ds[i][0] for i in range(min(2, len(ds)))]
        return torch.stack([x if torch.is_tensor(x) else torch.as_tensor(x) for x in xs]).to(device)
    return next(iter(train_loader))[0][:2].to(device)


def _check_contract(model, x):
    """Apply the conversion contract (neurocuda.contract). 5-D data: probe the
    model the way _forward_temporal calls it (4-D-native first, then 5-D)."""
    if x.dim() == 5:
        try:
            return check_convertible(model, x[:, 0])
        except UnsupportedOperationError:
            raise
        except (ValueError, RuntimeError):
            return check_convertible(model, x)
    return check_convertible(model, x)


# ========================================================================
# Sparsity Measurement
# ========================================================================

def measure_sparsity(snn_model, dataloader, device=None, max_batches=None):
    """Measure IF/LIF spiking sparsity on a dataloader."""
    if device is None: device = _device
    snn_model = snn_model.to(device).eval()
    spike_data = {}

    def make_hook(name):
        def hook(m, inp, out):
            if name not in spike_data:
                spike_data[name] = {"total": 0, "nonzero": 0}
            spike_data[name]["total"] += out.numel()
            spike_data[name]["nonzero"] += (out != 0).sum().item()
        return hook

    handles = []
    for n, m in snn_model.named_modules():
        if isinstance(m, (IFNeuron, LIFNeuron)):
            handles.append(m.register_forward_hook(make_hook(n)))

    with torch.no_grad():
        for i, (data, _) in enumerate(dataloader):
            if max_batches and i >= max_batches: break
            data = data.to(device)
            reset_spiking(snn_model)
            if data.dim() == 5:
                # Auto-detect 4D-native vs 5D-native model
                try:
                    snn_model(data[:, 0, :, :, :])  # 4D test
                    _4d_native = True
                except (ValueError, RuntimeError):
                    _4d_native = False
                for t in range(data.size(1)):
                    if _4d_native:
                        snn_model(data[:, t, :, :, :])       # 4D slice
                    else:
                        snn_model(data[:, t:t+1, :, :, :])   # 5D slice (T=1)
            else:
                snn_model(data)

    for h in handles: h.remove()
    total_all = sum(d["total"] for d in spike_data.values())
    nonzero = sum(d["nonzero"] for d in spike_data.values())
    sparsity = 100.0 * (1.0 - nonzero / max(total_all, 1))
    return sparsity, nonzero, total_all, spike_data


# ========================================================================
# Legacy API (backward compatible)
# ========================================================================

class Calibrator:
    """Legacy percentile-based calibrator. Use convert() for QCFS path."""
    def __init__(self, model, dataloader, device="cuda"):
        self.model = model.eval()
        self.device = device
        self.activations = {}
        self._collect(dataloader)
        self.thresholds = {}

    def _collect(self, dataloader):
        import numpy as np
        act_data = {}
        def hook_fn(name):
            def hook(module, input, output):
                if name not in act_data: act_data[name] = []
                act_data[name].append(output.detach().cpu().flatten().numpy())
            return hook
        handles = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.ReLU):
                handles.append(module.register_forward_hook(hook_fn(name)))
        with torch.no_grad():
            for data, _ in dataloader:
                self.model(data.to(self.device))
        for h in handles: h.remove()
        self.activations = act_data

    def compute_thresholds(self, percentile=95.0):
        import numpy as np
        for name, acts in self.activations.items():
            all_vals = np.concatenate(acts)
            self.thresholds[name] = max(
                float(np.percentile(all_vals, percentile)), 0.01)
        return self.thresholds
