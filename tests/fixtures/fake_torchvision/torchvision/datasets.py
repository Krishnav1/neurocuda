import torch
class CIFAR10(torch.utils.data.Dataset):
    """Deterministic synthetic CIFAR-10-shaped data (3x32x32, 10 classes)."""
    def __init__(self, root, train=True, download=False, transform=None):
        self.n = 6000 if train else 1000
        self.seed = 1 if train else 2
        self.transform = transform
    def __len__(self): return self.n
    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 100003 + i)
        x = torch.randn(3, 32, 32, generator=g)
        return (self.transform(x) if self.transform else x), int(i % 10)
