import csv
import io
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageChops
from torch.utils.data import DataLoader, Dataset

MANIFEST_DEFAULT = Path("data/processed/manifest.csv")
IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LABEL_TO_INT = {"authentic": 0, "forged": 1}


def compute_ela(image_rgb: Image.Image, quality: int = 90, scale: float = 25.0) -> Image.Image:
    """Create the 'UV light' (Error Level Analysis) map in memory."""
    rgb = image_rgb.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    recompressed = Image.open(buffer).convert("RGB")
    diff = ImageChops.difference(rgb, recompressed)
    diff_arr = np.asarray(diff, dtype=np.float32) * scale
    diff_arr = np.clip(diff_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(diff_arr)


def compute_noise_residual(image_rgb: Image.Image, scale: float = 1.2) -> np.ndarray:
    """Highlight sharp edges and unusually smooth/blurred erased patches."""
    gray = np.array(image_rgb.convert("L"), dtype=np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    noise = np.clip(np.abs(lap) * scale, 0, 255).astype(np.uint8)
    return noise


def build_model_input_array(image_rgb: Image.Image, mode: str = "hybrid") -> np.ndarray:
    """Build a 3-channel (H, W, 3) uint8 image array for ResNet-18."""
    rgb = image_rgb.convert("RGB")
    if mode == "rgb":
        return np.array(rgb, dtype=np.uint8)
    if mode == "ela":
        return np.array(compute_ela(rgb), dtype=np.uint8)
    if mode == "hybrid":
        gray = np.array(rgb.convert("L"), dtype=np.uint8)
        ela_gray = np.array(compute_ela(rgb).convert("L"), dtype=np.uint8)
        noise = compute_noise_residual(rgb)
        return np.stack([gray, ela_gray, noise], axis=-1)
    raise ValueError(f"Unknown input mode '{mode}'. Use 'hybrid', 'ela', or 'rgb'.")


def preprocess_pil_for_model(
    image_rgb: Image.Image,
    input_mode: str = "hybrid",
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Convert a PIL image into a normalized PyTorch tensor (3, H, W)."""
    # Compute forensic clues at native size first so small details stay crisp
    forensic_arr = build_model_input_array(image_rgb, mode=input_mode)
    resized = Image.fromarray(forensic_arr).resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    arr = np.array(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


def read_manifest(manifest_path: Path = MANIFEST_DEFAULT) -> list[dict]:
    """Read rows from manifest.csv."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Could not find {manifest_path}. Run 'python src\\data_prep.py' first."
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class MedicalForgeryDataset(Dataset):
    """PyTorch Dataset that feeds Real and Fake MRI clue layers to the AI."""

    def __init__(
        self,
        manifest_path: Path = MANIFEST_DEFAULT,
        split: str = "train",
        input_mode: str = "hybrid",
        image_size: int = IMAGE_SIZE,
        augment: bool = False,
        base_dir: Path | None = None,
    ):
        all_rows = read_manifest(Path(manifest_path))
        self.rows = [r for r in all_rows if r["split"] == split]
        if not self.rows:
            raise ValueError(f"No rows found for split='{split}' in {manifest_path}.")

        self.input_mode = input_mode
        self.image_size = image_size
        self.augment = augment
        self.base_dir = Path(base_dir) if base_dir is not None else None

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if self.base_dir is not None and not p.is_absolute():
            return self.base_dir / p
        return p

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        img_path = self._resolve_path(row["filepath"])
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            # Only lossless left-right flip so forensic clues stay valid
            if self.augment and random.random() < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            tensor = preprocess_pil_for_model(
                rgb, input_mode=self.input_mode, image_size=self.image_size
            )

        label = torch.tensor(LABEL_TO_INT[row["label"]], dtype=torch.long)
        return tensor, label


def create_dataloaders(
    manifest_path: Path = MANIFEST_DEFAULT,
    batch_size: int = 16,
    input_mode: str = "hybrid",
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
    base_dir: Path | None = None,
) -> dict[str, DataLoader]:
    """Create train, val, and test DataLoaders ready for PyTorch training."""
    loaders = {}
    for split in ("train", "val", "test"):
        ds = MedicalForgeryDataset(
            manifest_path=manifest_path,
            split=split,
            input_mode=input_mode,
            image_size=image_size,
            augment=(split == "train"),
            base_dir=base_dir,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def save_input_preview(manifest_path: Path, out_path: Path) -> None:
    """Save a visual showing the 3 clue layers fed into the AI for one fake scan."""
    rows = read_manifest(manifest_path)
    sample = next((r for r in rows if r["split"] == "train" and r["label"] == "forged"), rows[0])

    with Image.open(sample["filepath"]) as img:
        rgb = img.convert("RGB").copy()

    hybrid = build_model_input_array(rgb, mode="hybrid")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    axes[0].imshow(rgb)
    axes[0].set_title(f"Saved Scan\n({sample['forgery_type']})")

    axes[1].imshow(hybrid[..., 0], cmap="gray")
    axes[1].set_title("Layer 1:\nGrayscale MRI")

    axes[2].imshow(hybrid[..., 1], cmap="inferno")
    axes[2].set_title("Layer 2:\nELA ('UV Light')")

    axes[3].imshow(hybrid[..., 2], cmap="viridis")
    axes[3].set_title("Layer 3:\nNoise / Edge Map")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    manifest = MANIFEST_DEFAULT
    all_rows = read_manifest(manifest)

    # Confirm zero overlap across splits
    split_ids = {
        s: {r["source_id"] for r in all_rows if r["split"] == s}
        for s in ("train", "val", "test")
    }
    overlap = (
        len(split_ids["train"] & split_ids["val"])
        + len(split_ids["train"] & split_ids["test"])
        + len(split_ids["val"] & split_ids["test"])
    )

    loaders = create_dataloaders(manifest_path=manifest, batch_size=8, input_mode="hybrid")
    for name, loader in loaders.items():
        print(f"{name:5s} images: {len(loader.dataset)} ({len(loader)} batches of 8)")

    images, labels = next(iter(loaders["train"]))
    print("\nSample batch shape :", tuple(images.shape))
    print("Sample batch dtype :", images.dtype)
    print("Sample labels      :", labels.tolist(), "(0=Real, 1=Fake)")
    print(f"Leak check         : {'PASSED' if overlap == 0 else 'FAILED'} ({overlap} overlap)")

    preview_path = Path("outputs/model_input_preview.png")
    save_input_preview(manifest, preview_path)
    print(f"Saved preview      : {preview_path}")
