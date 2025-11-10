def __init__(self, patch_dir="data/patches", max_patches=50000, lesion_only=False):
    ...
    if lesion_only:
        self.data = [p for p,l in zip(self.data, self.labels) if l == 1]
        self.labels = [1]*len(self.data)
