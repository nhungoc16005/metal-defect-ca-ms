from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def apply_motion_blur(gray: np.ndarray, length: int = 11) -> np.ndarray:
    """Làm mờ chuyển động ngang trên băng chuyền (kernel ngang length px)."""
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0 / length
    return cv2.filter2D(gray, -1, kernel)


def apply_specular_glare(
    gray: np.ndarray,
    rng: np.random.Generator,
    amplitude: float = 0.35,
    sigma: float = 45.0,
) -> np.ndarray:
    """Thêm đốm sáng phản quang 2D Gaussian (amplitude=0.35, sigma=45 px)."""
    h, w = gray.shape[:2]
    cx = float(rng.uniform(w * 0.25, w * 0.75))
    cy = float(rng.uniform(h * 0.25, h * 0.75))

    y_grid, x_grid = np.mgrid[0:h, 0:w]
    gauss = np.exp(-(((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / (2.0 * sigma**2)))
    glare = gray.astype(np.float32) + (amplitude * 255.0) * gauss
    return np.clip(glare, 0, 255).astype(np.uint8)


def generate_stress_tests(processed_dir: str | Path, seed: int = 42):
    processed_dir = Path(processed_dir)
    manifest_dir = processed_dir / "manifests"
    df_clean = pd.read_csv(manifest_dir / "test_neu_clean.csv")
    rng = np.random.default_rng(seed)

    blur_records = []
    glare_records = []

    for row in df_clean.itertuples():
        gray = cv2.imread(str(processed_dir / row.image_path), cv2.IMREAD_GRAYSCALE)
        stem = Path(row.image_path).stem

        # 1. Motion Blur (mức vừa 7px & mức nặng 11px — lưu bản 11px cho test_blur chuẩn)
        blur_11 = apply_motion_blur(gray, length=11)
        blur_name = f"{stem}_blur11.png"
        cv2.imwrite(str(processed_dir / "stress_test/motion_blur" / blur_name), blur_11)
        blur_records.append(
            {
                "image_path": f"stress_test/motion_blur/{blur_name}",
                "class_name": row.class_name,
                "label": row.label,
                "source": "stress_blur",
                "orig_id": row.orig_id,
                "is_aug": False,
            }
        )

        # 2. Specular Glare
        glare_img = apply_specular_glare(gray, rng=rng, amplitude=0.35, sigma=45.0)
        glare_name = f"{stem}_glare.png"
        cv2.imwrite(str(processed_dir / "stress_test/glare" / glare_name), glare_img)
        glare_records.append(
            {
                "image_path": f"stress_test/glare/{glare_name}",
                "class_name": row.class_name,
                "label": row.label,
                "source": "stress_glare",
                "orig_id": row.orig_id,
                "is_aug": False,
            }
        )

    pd.DataFrame(blur_records).to_csv(manifest_dir / "test_blur.csv", index=False)
    pd.DataFrame(glare_records).to_csv(manifest_dir / "test_glare.csv", index=False)
    print(
        f"Đã sinh xong {len(blur_records)} ảnh Motion Blur và {len(glare_records)} ảnh Specular Glare."
    )
