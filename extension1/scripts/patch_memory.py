"""Shared reference-neighbour principle, applied to sets of image patch vectors."""
import numpy as np
import torch


class PatchMemory:
    def __init__(self, memory_size=2048, seed=2026, selection='kcenter'):
        self.memory_size, self.seed, self.selection = memory_size, seed, selection

    def fit(self, patches):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        rng = np.random.default_rng(self.seed)
        flat = patches.reshape(-1, patches.shape[-1])
        idx = rng.choice(len(flat), min(len(flat), 20000), replace=False)
        candidates = torch.as_tensor(np.asarray(flat[idx], dtype=np.float32), device=device)
        size = min(self.memory_size, len(candidates))
        if self.selection == 'random':
            selected = torch.arange(size, device=device)
        else:
            g = torch.Generator(device=device).manual_seed(self.seed)
            projection = torch.randn(candidates.shape[1], 64, generator=g, device=device) / 8
            compact = candidates @ projection
            selected = torch.empty(size, dtype=torch.long, device=device)
            distance = torch.full((len(compact),), float('inf'), device=device)
            current = 0
            for i in range(size):
                selected[i] = current
                d = torch.sum((compact-compact[current]) ** 2, dim=1)
                distance = torch.minimum(distance, d)
                current = int(torch.argmax(distance))
        self.bank = candidates[selected].cpu().numpy()
        return self

    def patch_distances(self, patches, k=1):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        bank = torch.as_tensor(self.bank, device=device)
        shape = patches.shape[:2]
        flat = patches.reshape(-1, patches.shape[-1])
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(flat), 1024):
                query = torch.as_tensor(np.asarray(flat[start:start+1024], dtype=np.float32), device=device)
                # cdist uses a matrix-multiply Euclidean implementation; clamp rounding noise.
                distances = torch.cdist(query, bank)
                scores = distances.topk(k=min(k, len(bank)), largest=False, dim=1).values.mean(dim=1)
                outputs.append(scores.cpu().numpy())
        return np.concatenate(outputs).reshape(shape)


def aggregate_patch_scores(scores, top_fraction):
    k = max(1, int(np.ceil(scores.shape[1]*top_fraction)))
    return np.mean(np.partition(scores, scores.shape[1]-k, axis=1)[:, -k:], axis=1)
