import cv2
import numpy as np


def make_fusion_3ch(gray: np.ndarray) -> np.ndarray:
    """
    Chuyển ảnh xám (224, 224) thành ảnh 3 kênh miền đặc trưng:
      - Kênh 0: Gray gốc (giữ sắc độ nền)
      - Kênh 1: CLAHE (clipLimit=2.0, tileGridSize=(8,8)) (tăng tương phản vết mờ)
      - Kênh 2: Bilateral Filter + Sobel magnitude (lọc nhiễu hạt + làm nổi biên vết nứt)
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    c0 = gray

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    c1 = clahe.apply(gray)

    blur = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    c2 = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)

    return np.stack([c0, c1, c2], axis=-1)


def convert_input_mode(gray: np.ndarray, input_mode: str = "fusion_3ch") -> np.ndarray:
    """Chọn 1 trong 3 chế độ kênh đầu vào để chạy Bảng 1."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    if input_mode == "fusion_3ch":
        return make_fusion_3ch(gray)
    elif input_mode == "gray_3ch":
        return np.stack([gray, gray, gray], axis=-1)
    elif input_mode == "clahe_3ch":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        c = clahe.apply(gray)
        return np.stack([c, c, c], axis=-1)
    else:
        raise ValueError(f"input_mode không hợp lệ: {input_mode}")


def augment_image_reflect(gray: np.ndarray, aug_type: str) -> np.ndarray:
    """
    Xoay hoặc lật ảnh xám (224, 224) dùng BORDER_REFLECT_101 (KHÔNG tạo viền đen).
    """
    h, w = gray.shape[:2]

    if aug_type == "flip_h":
        return cv2.flip(gray, 1)
    if aug_type == "flip_v":
        return cv2.flip(gray, 0)
    if aug_type == "rot_90":
        return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    if aug_type == "rot_180":
        return cv2.rotate(gray, cv2.ROTATE_180)
    if aug_type == "rot_270":
        return cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if aug_type.startswith("rot_"):
        angle = float(aug_type.split("_")[1])
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(
            gray,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    raise ValueError(f"aug_type không hợp lệ: {aug_type}")
