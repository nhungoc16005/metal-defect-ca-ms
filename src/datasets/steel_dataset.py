from pathlib import Path
import random
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from .transforms import convert_input_mode

CLASS_NAMES = [
    "crazing",  # 0
    "inclusion",  # 1
    "patches",  # 2
    "pitted_surface",  # 3
    "rolled-in_scale",  # 4
    "scratches",  # 5
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class SteelDefectDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        processed_root: str | Path,
        input_mode: str = "fusion_3ch",
        mean: list[float] | None = None,
        std: list[float] | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.processed_root = Path(processed_root)
        self.input_mode = input_mode
        self.mean = np.array(
            mean if mean is not None else [0.5, 0.5, 0.5], dtype=np.float32
        )
        self.std = np.array(
            std if std is not None else [0.25, 0.25, 0.25], dtype=np.float32
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.processed_root / row["image_path"]
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")

        if gray.shape != (224, 224):
            gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_LINEAR)

        img_3ch = convert_input_mode(gray, self.input_mode).astype(np.float32) / 255.0
        img_3ch = (img_3ch - self.mean) / self.std
        tensor = torch.from_numpy(np.transpose(img_3ch, (2, 0, 1))).float()
        return tensor, int(row["label"])


def compute_norm_stats(
    train_df: pd.DataFrame,
    processed_root: Path,
    input_mode: str,
) -> dict[str, list[float]]:
    """Tính mean/std chuẩn hóa trên thang [0, 1] CHỈ từ tập Train."""
    ch_sum = np.zeros(3, dtype=np.float64)
    ch_sq_sum = np.zeros(3, dtype=np.float64)
    n_pixels = 0

    for rel_path in train_df["image_path"]:
        gray = cv2.imread(str(processed_root / rel_path), cv2.IMREAD_GRAYSCALE)
        if gray.shape != (224, 224):
            gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_LINEAR)
        img = convert_input_mode(gray, input_mode).astype(np.float64) / 255.0
        ch_sum += img.sum(axis=(0, 1))
        ch_sq_sum += (img**2).sum(axis=(0, 1))
        n_pixels += img.shape[0] * img.shape[1]

    mean = ch_sum / n_pixels
    var = np.maximum(ch_sq_sum / n_pixels - mean**2, 1e-8)
    std = np.sqrt(var)
    return {
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }


def _load_if_exists(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(
        columns=["image_path", "class_name", "label", "source", "orig_id", "is_aug"]
    )


def build_dataloaders(
    manifest_dir: str,
    batch_size: int = 32,
    num_workers: int = 2,
    input_mode: str = "fusion_3ch",  # "fusion_3ch" | "gray_3ch" | "clahe_3ch"
    use_enriched_train: bool = True,
    use_offline_aug: bool = True,
    seed: int = 42,
) -> tuple[dict[str, DataLoader], dict[str, list[float]]]:
    manifest_path = Path(manifest_dir)
    processed_root = manifest_path.parent

    if use_offline_aug and (manifest_path / "train_aug.csv").exists():
        train_df = pd.read_csv(manifest_path / "train_aug.csv")
    else:
        train_df = pd.read_csv(manifest_path / "train_raw.csv")

    val_df = pd.read_csv(manifest_path / "val.csv")

    if not use_enriched_train:
        train_df = train_df[train_df["source"] == "neu"].reset_index(drop=True)
        val_df = val_df[val_df["source"] == "neu"].reset_index(drop=True)

    norm_stats = compute_norm_stats(train_df, processed_root, input_mode)

    split_dfs = {
        "train": train_df,
        "val": val_df,
        "test_neu_clean": _load_if_exists(manifest_path / "test_neu_clean.csv"),
        "test_enriched": _load_if_exists(manifest_path / "test_enriched.csv"),
        "test_blur": _load_if_exists(manifest_path / "test_blur.csv"),
        "test_glare": _load_if_exists(manifest_path / "test_glare.csv"),
    }

    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed)

    loaders = {}
    for split_name, df in split_dfs.items():
        if len(df) == 0:
            continue
        ds = SteelDefectDataset(
            df=df,
            processed_root=processed_root,
            input_mode=input_mode,
            mean=norm_stats["mean"],
            std=norm_stats["std"],
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=g if split_name == "train" else None,
        )

    return loaders, norm_stats
