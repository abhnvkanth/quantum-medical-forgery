import io
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

from dataset import MANIFEST_DEFAULT, read_manifest

FORGERY_LABELS = (
    ("copy_move", "Copy-Move"),
    ("splice", "Splice"),
    ("removal", "Removal"),
)


def compute_clear_ela(image_rgb: Image.Image, quality: int = 75) -> np.ndarray:
    """Compute ELA and auto-brighten it so details are clear to human eyes."""
    rgb = image_rgb.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    recompressed = Image.open(buffer).convert("RGB")
    diff = ImageChops.difference(rgb, recompressed)
    gray = np.asarray(diff.convert("L"), dtype=np.float32)

    # Stretch brightness to the 99th percentile so dark maps become readable
    p99 = float(np.percentile(gray, 99.0))
    if p99 > 0:
        gray = np.clip((gray / p99) * 255.0, 0, 255)
    return gray.astype(np.uint8)


def get_edit_mask(real_rgb: np.ndarray, fake_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the raw pixel difference map and a clean mask of the edited spot."""
    diff = (
        np.abs(fake_rgb.astype(np.int16) - real_rgb.astype(np.int16))
        .max(axis=-1)
        .astype(np.uint8)
    )
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)
    peak = int(diff_blur.max())
    if peak < 10:
        return diff, np.zeros(real_rgb.shape[:2], dtype=np.uint8)

    thresh_val = max(12, int(peak * 0.25))
    _, mask = cv2.threshold(diff_blur, thresh_val, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return diff, mask


def highlight_edit(fake_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Add a soft red tint and crisp red outline over the edited area."""
    out = fake_rgb.astype(np.float32).copy()
    inside = mask > 0
    if inside.any():
        tint = np.array([255.0, 60.0, 60.0], dtype=np.float32)
        out[inside] = out[inside] * 0.78 + tint * 0.22
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big_contours = [c for c in contours if cv2.contourArea(c) > 25]
    if big_contours:
        cv2.drawContours(out_u8, big_contours, -1, (255, 65, 65), 2)
    return out_u8


def pick_best_examples(rows: list[dict], max_candidates: int = 80) -> dict[str, tuple[str, str]]:
    """Pick the clearest central-brain example for each forgery type."""
    reals = {
        r["source_id"]: r["filepath"]
        for r in rows
        if r["split"] == "train" and r["label"] == "authentic"
    }

    best: dict[str, tuple[float, tuple[str, str]]] = {}
    fallback: dict[str, tuple[str, str]] = {}
    checked = {ftype: 0 for ftype, _ in FORGERY_LABELS}

    for r in rows:
        if r["split"] != "train" or r["label"] != "forged":
            continue
        ftype = r["forgery_type"]
        if ftype not in checked or r["source_id"] not in reals:
            continue
        if checked[ftype] >= max_candidates:
            continue

        pair = (reals[r["source_id"]], r["filepath"])
        fallback.setdefault(ftype, pair)
        checked[ftype] += 1

        with Image.open(pair[0]) as r_img:
            real_rgb = np.array(r_img.convert("RGB"), dtype=np.uint8)
        with Image.open(pair[1]) as f_img:
            fake_rgb = np.array(f_img.convert("RGB"), dtype=np.uint8)

        diff, mask = get_edit_mask(real_rgb, fake_rgb)
        ys, xs = np.where(mask > 0)
        if len(ys) < 350 or len(ys) > 8000:
            continue

        h, w = mask.shape
        cy, cx = float(ys.mean()) / h, float(xs.mean()) / w
        center_dist = ((cy - 0.5) ** 2 + (cx - 0.5) ** 2) ** 0.5
        mean_diff = float(diff[mask > 0].mean())
        brightness = min(float(real_rgb.mean()), 80.0)

        # Favor noticeable edits closer to the middle of the brain scan
        score = mean_diff - (center_dist * 60.0) + (brightness * 0.25)
        if ftype not in best or score > best[ftype][0]:
            best[ftype] = (score, pair)

    selected = {}
    for ftype, _ in FORGERY_LABELS:
        selected[ftype] = best[ftype][1] if ftype in best else fallback[ftype]
    return selected


def hide_frame(ax) -> None:
    """Hide ticks and borders while keeping row labels visible."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    rows = read_manifest(MANIFEST_DEFAULT)
    examples = pick_best_examples(rows)

    fig, axes = plt.subplots(
        2,
        len(FORGERY_LABELS),
        figsize=(8.6, 5.2),
        gridspec_kw={"wspace": 0.04, "hspace": 0.05},
    )

    for col, (ftype, title) in enumerate(FORGERY_LABELS):
        real_path, fake_path = examples[ftype]
        with Image.open(real_path) as r_img:
            real_rgb = np.array(r_img.convert("RGB"), dtype=np.uint8)
        with Image.open(fake_path) as f_img:
            fake_pil = f_img.convert("RGB").copy()
            fake_rgb = np.array(fake_pil, dtype=np.uint8)

        _, mask = get_edit_mask(real_rgb, fake_rgb)
        marked_fake = highlight_edit(fake_rgb, mask)
        ela_bright = compute_clear_ela(fake_pil, quality=75)

        axes[0, col].imshow(marked_fake)
        axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=8)
        hide_frame(axes[0, col])

        axes[1, col].imshow(ela_bright, cmap="inferno")
        hide_frame(axes[1, col])

    axes[0, 0].set_ylabel("Fake\n(edit marked)", fontsize=10, fontweight="bold", labelpad=8)
    axes[1, 0].set_ylabel("ELA\n(Q75, auto)", fontsize=10, fontweight="bold", labelpad=8)

    out_path = Path("outputs/sample_forgeries.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"Saved clearer compact preview: {out_path}")


if __name__ == "__main__":
    main()
