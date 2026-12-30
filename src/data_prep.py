import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops
from tqdm import tqdm

IMAGE_SIZE = 256
JPEG_QUALITY = 92
VALID_EXTS = {".jpg", ".jpeg", ".png"}
FORGERY_TYPES = ("copy_move", "splice", "removal")


def compute_ela(image_rgb: Image.Image, quality: int = 90, scale: float = 15.0) -> Image.Image:
    """Create the 'UV light' (Error Level Analysis) map in memory."""
    image_rgb = image_rgb.convert("RGB")
    buffer = io.BytesIO()
    image_rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    recompressed = Image.open(buffer).convert("RGB")
    diff = ImageChops.difference(image_rgb, recompressed)
    diff_arr = np.asarray(diff, dtype=np.float32) * scale
    diff_arr = np.clip(diff_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(diff_arr)


def file_md5(path: Path) -> str:
    """Return a short fingerprint of a file so exact duplicates are caught."""
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def load_normalized_rgb(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Open an image safely and resize it to a clean square RGB array."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        return np.array(img, dtype=np.uint8)


def save_jpeg(arr: np.ndarray, out_path: Path, quality: int = JPEG_QUALITY) -> None:
    """Save both real and fake images identically so the AI cannot cheat."""
    Image.fromarray(arr).save(out_path, format="JPEG", quality=quality)


def _soft_elliptical_mask(height: int, width: int) -> np.ndarray:
    """Build a soft, feathered oval mask so edits blend naturally."""
    mask = np.zeros((height, width), dtype=np.float32)
    center = (width // 2, height // 2)
    axes = (max(1, width // 2 - 2), max(1, height // 2 - 2))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

    kernel_size = max(3, (min(height, width) // 5) | 1)
    mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    return mask[..., np.newaxis]


def _pick_tissue_box(
    img: np.ndarray,
    ph: int,
    pw: int,
    rng: np.random.Generator,
    avoid_top_left: tuple[int, int] | None = None,
    min_dist: tuple[int, int] = (0, 0),
    tries: int = 30,
) -> tuple[int, int]:
    """Pick a patch over actual brain tissue instead of empty black corners."""
    h, w = img.shape[:2]
    max_y = max(0, h - ph)
    max_x = max(0, w - pw)

    best_valid = None
    best_valid_score = -1.0
    best_any = (0, 0)
    best_any_score = -1.0

    for _ in range(tries):
        y = int(rng.integers(0, max_y + 1))
        x = int(rng.integers(0, max_x + 1))
        patch = img[y:y + ph, x:x + pw]
        score = float(patch.mean()) + float(patch.std())

        if score > best_any_score:
            best_any_score = score
            best_any = (y, x)

        if avoid_top_left is not None:
            ay, ax = avoid_top_left
            if abs(y - ay) <= min_dist[0] and abs(x - ax) <= min_dist[1]:
                continue

        if score > best_valid_score:
            best_valid_score = score
            best_valid = (y, x)

        if float(patch.mean()) > 35.0 and float(patch.std()) > 15.0:
            return y, x

    if best_valid is not None:
        return best_valid
    return best_any


def apply_copy_move(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Copy a patch from one brain area and blend it onto another area."""
    h, w = img.shape[:2]
    ph = int(rng.integers(h // 8, max(h // 8 + 1, h // 4)))
    pw = int(rng.integers(w // 8, max(w // 8 + 1, w // 4)))

    sy, sx = _pick_tissue_box(img, ph, pw, rng)
    dy, dx = _pick_tissue_box(
        img,
        ph,
        pw,
        rng,
        avoid_top_left=(sy, sx),
        min_dist=(ph // 2, pw // 2),
    )

    patch = img[sy:sy + ph, sx:sx + pw].astype(np.float32)
    roi = img[dy:dy + ph, dx:dx + pw].astype(np.float32)
    alpha = _soft_elliptical_mask(ph, pw)

    out = img.copy()
    out[dy:dy + ph, dx:dx + pw] = (patch * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return out


def apply_splice(target: np.ndarray, donor: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cut a patch from another person's scan and blend it onto this scan."""
    th, tw = target.shape[:2]
    dh, dw = donor.shape[:2]

    ph = min(int(rng.integers(th // 10, max(th // 10 + 1, th // 5))), dh - 4)
    pw = min(int(rng.integers(tw // 10, max(tw // 10 + 1, tw // 5))), dw - 4)

    sy, sx = _pick_tissue_box(donor, ph, pw, rng)
    dy, dx = _pick_tissue_box(target, ph, pw, rng)

    patch = donor[sy:sy + ph, sx:sx + pw].astype(np.float32)
    roi = target[dy:dy + ph, dx:dx + pw].astype(np.float32)

    # Match brightness partway so the edit looks more realistic
    patch = np.clip(patch + 0.5 * (roi.mean() - patch.mean()), 0, 255)
    alpha = _soft_elliptical_mask(ph, pw)

    out = target.copy()
    out[dy:dy + ph, dx:dx + pw] = (patch * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return out


def apply_removal(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Erase a small oval spot using OpenCV inpainting."""
    h, w = img.shape[:2]
    ry = int(rng.integers(max(10, h // 16), max(12, h // 9)))
    rx = int(rng.integers(max(10, w // 16), max(12, w // 9)))

    ty, tx = _pick_tissue_box(img, 2 * ry, 2 * rx, rng)
    center = (tx + rx, ty + ry)
    angle = int(rng.integers(0, 180))

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, center, (rx, ry), angle, 0, 360, 255, -1)
    return cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def collect_unique_images(raw_dir: Path) -> tuple[list[tuple[str, Path]], int, int]:
    """Find readable images inside raw_dir and drop exact duplicates."""
    candidates = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
    )

    seen_hashes: set[str] = set()
    unique: list[tuple[str, Path]] = []
    skipped_dups = 0
    skipped_bad = 0

    for path in tqdm(candidates, desc="Checking raw images"):
        try:
            with Image.open(path) as img:
                img.verify()
            digest = file_md5(path)
        except Exception:
            skipped_bad += 1
            continue

        if digest in seen_hashes:
            skipped_dups += 1
            continue

        seen_hashes.add(digest)
        unique.append((digest, path))

    return unique, skipped_dups, skipped_bad


def save_preview_grid(examples: dict[str, dict], out_path: Path) -> None:
    """Save a Real vs. Fake vs. ELA visual grid for your report and sanity check."""
    ordered = [ft for ft in FORGERY_TYPES if ft in examples]
    if not ordered:
        return

    fig, axes = plt.subplots(len(ordered), 3, figsize=(10, 3.3 * len(ordered)))
    if len(ordered) == 1:
        axes = np.array([axes])

    for row, ftype in enumerate(ordered):
        info = examples[ftype]
        with Image.open(info["real_path"]) as r_img:
            real_rgb = r_img.convert("RGB").copy()
        with Image.open(info["fake_path"]) as f_img:
            fake_rgb = f_img.convert("RGB").copy()
        ela_rgb = compute_ela(fake_rgb)

        axes[row, 0].imshow(real_rgb)
        axes[row, 0].set_title(f"Real ({ftype})")
        axes[row, 1].imshow(fake_rgb)
        axes[row, 1].set_title(f"Fake ({ftype})")
        axes[row, 2].imshow(ela_rgb)
        axes[row, 2].set_title("ELA ('UV Light')")

        for col in range(3):
            axes[row, col].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free MRI forgery dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--max-images",
        type=int,
        default=1200,
        help="Max clean scans to use (0 = use all). 1200 clean -> 2400 total images.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.raw_dir.exists():
        raise SystemExit(f"Folder not found: {args.raw_dir}. Extract your Kaggle zip there first.")

    unique_items, skipped_dups, skipped_bad = collect_unique_images(args.raw_dir)
    print(f"Found {len(unique_items)} unique readable scans "
          f"(skipped {skipped_dups} duplicates, {skipped_bad} unreadable files).")

    if len(unique_items) < 20:
        raise SystemExit(
            f"Only found {len(unique_items)} usable images in {args.raw_dir}. "
            "Extract the Brain MRI dataset into data/raw first."
        )

    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(len(unique_items))
    unique_items = [unique_items[i] for i in indices]

    if args.max_images > 0 and len(unique_items) > args.max_images:
        unique_items = unique_items[:args.max_images]
        print(f"Using {len(unique_items)} clean scans (change --max-images to use more).")

    total = len(unique_items)
    n_train = int(total * 0.70)
    n_val = int(total * 0.15)
    splits = {
        "train": unique_items[:n_train],
        "val": unique_items[n_train:n_train + n_val],
        "test": unique_items[n_train + n_val:],
    }

    manifest_rows: list[dict] = []
    preview_examples: dict[str, dict] = {}
    counts: dict[str, dict[str, int]] = {}
    forgery_counts: dict[str, int] = {ft: 0 for ft in FORGERY_TYPES}

    for split_name, items in splits.items():
        auth_dir = args.out_dir / split_name / "authentic"
        forg_dir = args.out_dir / split_name / "forged"
        auth_dir.mkdir(parents=True, exist_ok=True)
        forg_dir.mkdir(parents=True, exist_ok=True)

        # Clean old JPGs if re-running this script
        for folder in (auth_dir, forg_dir):
            for old_jpg in folder.glob("*.jpg"):
                old_jpg.unlink()

        counts[split_name] = {"authentic": 0, "forged": 0}

        for idx, (source_id, img_path) in enumerate(
            tqdm(items, desc=f"Building {split_name} split")
        ):
            clean_rgb = load_normalized_rgb(img_path, IMAGE_SIZE)

            # 1. Save real copy
            real_name = f"{source_id}_real.jpg"
            real_path = auth_dir / real_name
            save_jpeg(clean_rgb, real_path, JPEG_QUALITY)
            counts[split_name]["authentic"] += 1
            manifest_rows.append({
                "filepath": str(real_path).replace("\\", "/"),
                "label": "authentic",
                "split": split_name,
                "forgery_type": "none",
                "source_id": source_id,
            })

            # 2. Pick forgery type in balanced rotation
            ftype = FORGERY_TYPES[idx % len(FORGERY_TYPES)]
            if ftype == "copy_move":
                fake_rgb = apply_copy_move(clean_rgb, rng)
            elif ftype == "removal":
                fake_rgb = apply_removal(clean_rgb, rng)
            else:
                # Donor comes ONLY from the SAME split to avoid leakage
                donor_idx = idx
                if len(items) > 1:
                    while donor_idx == idx:
                        donor_idx = int(rng.integers(0, len(items)))
                donor_rgb = load_normalized_rgb(items[donor_idx][1], IMAGE_SIZE)
                fake_rgb = apply_splice(clean_rgb, donor_rgb, rng)

            fake_name = f"{source_id}_{ftype}.jpg"
            fake_path = forg_dir / fake_name
            save_jpeg(fake_rgb, fake_path, JPEG_QUALITY)
            counts[split_name]["forged"] += 1
            forgery_counts[ftype] += 1
            manifest_rows.append({
                "filepath": str(fake_path).replace("\\", "/"),
                "label": "forged",
                "split": split_name,
                "forgery_type": ftype,
                "source_id": source_id,
            })

            if split_name == "train" and ftype not in preview_examples:
                preview_examples[ftype] = {"real_path": real_path, "fake_path": fake_path}

    # Save manifest CSV
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filepath", "label", "split", "forgery_type", "source_id"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Automatic anti-cheating leak check
    train_ids = {r["source_id"] for r in manifest_rows if r["split"] == "train"}
    val_ids = {r["source_id"] for r in manifest_rows if r["split"] == "val"}
    test_ids = {r["source_id"] for r in manifest_rows if r["split"] == "test"}
    overlap = len(train_ids & val_ids) + len(train_ids & test_ids) + len(val_ids & test_ids)

    preview_path = args.outputs_dir / "sample_forgeries.png"
    save_preview_grid(preview_examples, preview_path)

    summary = {
        "clean_scans_used": total,
        "total_images_generated": len(manifest_rows),
        "skipped_duplicates": skipped_dups,
        "skipped_unreadable": skipped_bad,
        "image_size": IMAGE_SIZE,
        "jpeg_quality": JPEG_QUALITY,
        "seed": args.seed,
        "splits": counts,
        "forgery_type_counts": forgery_counts,
        "leak_overlap_count": overlap,
    }
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.outputs_dir / "data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Dataset Summary ---")
    for split_name, c in counts.items():
        print(f"{split_name:5s}: {c['authentic']} authentic | {c['forged']} forged")
    print("Forgery breakdown:", forgery_counts)
    print(f"Leak check: {'PASSED' if overlap == 0 else 'FAILED'} ({overlap} shared source scans)")
    print(f"Saved manifest: {manifest_path}")
    print(f"Saved summary : {summary_path}")
    print(f"Saved preview : {preview_path}")


if __name__ == "__main__":
    main()
