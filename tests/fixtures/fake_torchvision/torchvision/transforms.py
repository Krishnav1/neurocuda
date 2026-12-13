class Compose:
    def __init__(self, ts): self.ts = ts
    def __call__(self, x):
        for t in self.ts: x = t(x)
        return x
class ToTensor:
    def __call__(self, x): return x
class Normalize:
    def __init__(self, *a, **k): pass
    def __call__(self, x): return x
