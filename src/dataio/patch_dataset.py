import os, numpy as np, torch
from torch.utils.data import Dataset, DataLoader

def _load_stack(dir_path):
    files = []
    if os.path.exists(dir_path):
        files = [os.path.join(dir_path, f) for f in os.listdir(dir_path)
                 if f.endswith(".npy") and not f.startswith(".")]

    stacks = []
    for f in files:
        arr = np.load(f)

        # Accept shapes (N,64,64) or (64,64)
        if arr.ndim == 4 and arr.shape[-1] == 1:  
            arr = arr.squeeze(-1)
        if arr.ndim == 2:  
            arr = arr[np.newaxis, ...]
        if arr.ndim != 3:
            print(f"⚠️ Skipping file with bad shape {arr.shape} -> {f}")
            continue

        stacks.append(arr.astype(np.float32))

    if len(stacks) == 0:
        return np.empty((0,64,64), dtype=np.float32)

    return np.vstack(stacks)


class PatchDataset(Dataset):
    def __init__(self, nawm_dir="data/patches", lesion_dir="data/lesion_patches",
                 max_patches=20000, balance=True):
        
        Xn = _load_stack(nawm_dir)
        Xl = _load_stack(lesion_dir)

        n_n, n_l = len(Xn), len(Xl)

        if balance and n_l > 0:
            k = min(n_l, n_n)
            Xn = Xn[:k]
            Xl = Xl[:k]

        X = np.concatenate([Xn, Xl], axis=0) if n_l > 0 else Xn
        y = np.concatenate([np.zeros(len(Xn)), np.ones(len(Xl))], axis=0) if n_l > 0 else np.zeros(len(Xn))

        idx = np.random.permutation(len(X))
        self.X = X[idx][:max_patches]
        self.Y = y[idx][:max_patches].astype(np.int64)

        print(f"✅ Loaded {len(self.X)} patches | Lesion: {self.Y.sum()} | NAWM: {len(self.Y)-self.Y.sum()}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        raw = self.X[i]

        # Normalize per patch — preserve contrast for CAM
        mn, mx = raw.min(), raw.max()
        if mx > mn:
            x = (raw - mn) / (mx - mn)
        else:
            x = raw * 0

        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # (1,64,64)
        y = torch.tensor(self.Y[i], dtype=torch.long)

        return x, y


def get_dataloader(batch_size=16):
    return DataLoader(PatchDataset(), batch_size=batch_size, shuffle=True, num_workers=0)


if __name__ == "__main__":
    loader = get_dataloader()
    for X, y in loader:
        print("Batch", X.shape, y[:8])
        break
