"""HLS Burn Scars data: download, the fixed train/val/test split and tile loading."""
import glob
import io
import os

import numpy as np

SEED = 42
DATASET = "ibm-nasa-geospatial/hls_burn_scars"


def download(cache_dir=None):
    """Downloads the parquet version of the dataset from Hugging Face and returns the local folder."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=DATASET, repo_type="dataset", revision="refs/convert/parquet",
                             allow_patterns=["*.parquet"], cache_dir=cache_dir)


def _read_tiff(obj):
    import tifffile
    src = obj["bytes"] if obj.get("bytes") is not None else obj["path"]
    return tifffile.imread(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)


class HLSBurnScars:
    """The split used in the whole project (same as SatRisk-Net).

    The Hugging Face "train" split is shuffled with seed 42 and cut 85/15 into train (459 tiles) and
    validation (81 tiles). The Hugging Face "test" split (264 tiles) stays locked until `allow_test=True`.
    Each tile is an image (512, 512, 6) of float32 reflectance in the band order Blue, Green, Red, NIR,
    SWIR1, SWIR2 and a mask (512, 512): 1 burn scar, 0 not burned, -1 missing.
    """

    def __init__(self, local_path, allow_test=False, seed=SEED):
        from datasets import Image as HFImage, load_dataset
        parquets = sorted(glob.glob(os.path.join(local_path, "**", "*.parquet"), recursive=True))

        def load_split(name):
            files = [p for p in parquets if f"/{name}/" in p]
            ds = load_dataset("parquet", data_files=files, split="train")
            for col in ds.column_names:              # keep raw TIFF bytes, decode them ourselves
                ds = ds.cast_column(col, HFImage(decode=False))
            return ds

        self.hf_train, self.hf_test = load_split("train"), load_split("test")
        idx = np.arange(len(self.hf_train))
        np.random.default_rng(seed).shuffle(idx)
        n_train = int(len(self.hf_train) * 0.85)
        self.train_idx, self.val_idx = sorted(idx[:n_train].tolist()), sorted(idx[n_train:].tolist())
        self.allow_test = allow_test

    def __len__(self):
        return len(self.hf_train) + len(self.hf_test)

    def size(self, split):
        return {"train": len(self.train_idx), "val": len(self.val_idx), "test": len(self.hf_test)}[split]

    def load(self, split, i):
        if split == "test" and not self.allow_test:
            raise RuntimeError("The test set is locked until the final evaluation (pass allow_test=True).")
        ds, idx = {"train": (self.hf_train, self.train_idx), "val": (self.hf_train, self.val_idx),
                   "test": (self.hf_test, None)}[split]
        ex = ds[idx[i] if idx is not None else i]
        img = np.asarray(_read_tiff(ex["image"]), dtype=np.float32)
        if img.shape[0] == 6 and img.shape[-1] != 6:  # (C, H, W) -> (H, W, C)
            img = np.transpose(img, (1, 2, 0))
        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
        mask = np.squeeze(np.asarray(_read_tiff(ex["annotation"]))).astype(np.int16)
        return img, mask

    def tiles(self, split, n=None):
        n = self.size(split) if n is None else min(n, self.size(split))
        return [self.load(split, i) for i in range(n)]
