"""Post-conversion SNN fine-tuning with surrogate gradients (BPTT).

Each batch is one independent sequence:
  * neuron state is reset before the sequence (neurocuda.temporal.run_snn);
  * static input runs for exactly T steps, 5-D input (B, T, C, H, W) frame by
    frame; the autograd graph is kept across all steps of the sequence, so
    gradients flow back through time (IF membrane recurrence, surrogate spike);
  * after the optimiser step the state is reset again, which detaches the
    graph, so nothing carries over to the next batch.

IFNeuron thresholds are buffers and stay fixed here. Parameters whose name
contains "thresh" and that require gradients (e.g. a QCFS lambda) get their own
learning rate, ``threshold_lr``.
"""
import copy

import torch
import torch.nn as nn

from .temporal import reset_state


def _default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FineTuner:
    """Fine-tune a converted SNN with BPTT over T timesteps.

    Args:
        snn_model: stateful SNN (IF/LIF neurons).
        train_loader: training data.
        device: torch device (default: CUDA if available, else CPU).
        T: timesteps per static sample (default 16).
        encoding: "analog" or "rate" (see neurocuda.temporal).
        val_loader: optional validation data; when given, the epoch with the
            best validation accuracy is restored at the end. Never pass test data.
        threshold_lr: learning rate for trainable threshold parameters
            (names containing "thresh"); default: the weight learning rate.
        grad_clip: max gradient norm (None disables clipping).
    """

    def __init__(self, snn_model, train_loader, device=None, *, T=16, encoding="analog",
                 val_loader=None, threshold_lr=None, grad_clip=1.0):
        self.snn = snn_model
        self.loader = train_loader
        self.device = torch.device(device) if device is not None else _default_device()
        self.T = T
        self.encoding = encoding
        self.val_loader = val_loader
        self.threshold_lr = threshold_lr
        self.grad_clip = grad_clip
        self.history = []

    def _threshold_lr(self, weight_lr):
        return weight_lr if self.threshold_lr is None else self.threshold_lr

    def _forward(self, data, grad):
        from .converter import _snn_forward
        return _snn_forward(self.snn, data, self.T, self.encoding, grad=grad)

    def evaluate(self, loader):
        """Accuracy (%) on ``loader``; state reset per batch."""
        self.snn.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                out = self._forward(data, grad=False)
                correct += (out.argmax(1) == target).sum().item()
                total += target.size(0)
        reset_state(self.snn)
        return 100.0 * correct / max(total, 1)

    def train(self, epochs=3, lr_schedule=None):
        """Fine-tune for ``epochs`` epochs; lr_schedule[i] is the weight LR of epoch i."""
        if lr_schedule is None:
            lr_schedule = [1e-5, 5e-6, 1e-6][:max(epochs, 1)]
        self.snn.to(self.device)
        thresh_p = [p for n, p in self.snn.named_parameters() if "thresh" in n and p.requires_grad]
        weight_p = [p for n, p in self.snn.named_parameters() if "thresh" not in n and p.requires_grad]
        groups = [{"params": weight_p, "lr": lr_schedule[0], "role": "weights"}]
        if thresh_p:
            groups.append({"params": thresh_p, "lr": self._threshold_lr(lr_schedule[0]), "role": "thresholds"})
        opt = torch.optim.AdamW(groups)
        crit = nn.CrossEntropyLoss()
        best_acc, best_state = None, None

        for epoch in range(epochs):
            lr = lr_schedule[min(epoch, len(lr_schedule) - 1)]
            for g in opt.param_groups:
                g["lr"] = lr if g["role"] == "weights" else self._threshold_lr(lr)
            self.snn.train()
            losses = []
            for data, target in self.loader:
                data, target = data.to(self.device), target.to(self.device)
                opt.zero_grad()
                loss = crit(self._forward(data, grad=True), target)
                loss.backward()
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.snn.parameters(), self.grad_clip)
                opt.step()
                reset_state(self.snn)  # drop state and graph before the next batch
                losses.append(loss.item())
            entry = {"epoch": epoch + 1, "lr": lr, "train_loss": sum(losses) / max(len(losses), 1)}
            if self.val_loader is not None:
                entry["val_accuracy"] = self.evaluate(self.val_loader)
                if best_acc is None or entry["val_accuracy"] > best_acc:
                    best_acc, best_state = entry["val_accuracy"], copy.deepcopy(self.snn.state_dict())
            self.history.append(entry)

        if best_state is not None:
            self.snn.load_state_dict(best_state)
        self.snn.eval()
        return self.snn


def finetune(snn_model, train_loader, epochs=3, device=None, lr_schedule=None, *, T=16, encoding="analog",
             val_loader=None, threshold_lr=None):
    """
    Fine-tune a converted SNN with surrogate-gradient BPTT (see module docstring).

    Args:
        snn_model: Converted SNN model (modified in place and returned).
        train_loader: DataLoader with training data.
        epochs: Number of fine-tuning epochs (default 3).
        device: torch device (default: CUDA if available, else CPU).
        lr_schedule: per-epoch weight learning rates (default [1e-5, 5e-6, 1e-6]).
        T: timesteps per static sample (default 16).
        encoding: "analog" or "rate".
        val_loader: optional validation data for best-epoch selection.
        threshold_lr: learning rate for trainable threshold parameters.

    Returns:
        Fine-tuned SNN model (eval mode). Per-epoch history: snn_model.neurocuda_finetune_history.
    """
    ft = FineTuner(snn_model, train_loader, device, T=T, encoding=encoding,
                   val_loader=val_loader, threshold_lr=threshold_lr)
    ft.train(epochs, lr_schedule)
    ft.snn.neurocuda_finetune_history = ft.history
    return ft.snn
