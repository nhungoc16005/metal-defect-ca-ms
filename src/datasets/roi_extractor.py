from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .transforms import augment_image_reflect

CLASS_NAMES = [
    "crazing",  # 0
    "inclusion",  # 1
    "patches",  # 2
    "pitted_surface",  # 3
    "rolled-in_scale",  # 4
    "scratches",  # 5
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

SEVERSTAL_CLASS_MAP = {
    1: "pitted_surface",
    2: "crazing",
    3: "scratches",
    4: "patches",
}

AUG_OPS = [
    "rot_-30",
    "rot_-15",
    "rot_15",
    "rot_30",
    "rot_90",
    "rot_180",
    "rot_270",
    "flip_h",
    "flip_v",
]


def rle_decode(rle_str: str, shape: tuple[int, int] = (256, 1600)) -> np.ndarray:
    """Giải mã RLE mask của Severstal (đánh chỉ số theo cột - Fortran order)."""
    s = rle_str.split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask.reshape(shape, order="F")


def crop_square_reflect(
    gray: np.ndarray, x: int, y: int, w: int, h: int, target_size: int = 224
) -> np.ndarray:
    """Cắt ô vuông tối thiểu 224x224 quanh tâm bbox; chạm biên thì đệm gương BORDER_REFLECT_101."""
    img_h, img_w = gray.shape[:2]
    cx = x + w // 2
    cy = y + h // 2
    side = max(target_size, w + 16, h + 16)

    x1 = cx - side // 2
    y1 = cy - side // 2
    x2 = x1 + side
    y2 = y1 + side

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - img_w)
    pad_bottom = max(0, y2 - img_h)

    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        gray = cv2.copyMakeBorder(
            gray,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )
        x1 += pad_left
        x2 += pad_left
        y1 += pad_top
        y2 += pad_top

    patch = gray[y1:y2, x1:x2]
    if patch.shape != (target_size, target_size):
        patch = cv2.resize(
            patch, (target_size, target_size), interpolation=cv2.INTER_LINEAR
        )
    return patch


def pad_square_and_resize(gray: np.ndarray, target_size: int = 224) -> np.ndarray:
    """Đệm gương thành hình vuông nếu lệch tỷ lệ, rồi resize 224x224."""
    h, w = gray.shape[:2]
    if h != w:
        side = max(h, w)
        pt = (side - h) // 2
        pb = side - h - pt
        pl = (side - w) // 2
        pr = side - w - pl
        gray = cv2.copyMakeBorder(
            gray, pt, pb, pl, pr, borderType=cv2.BORDER_REFLECT_101
        )
    if gray.shape != (target_size, target_size):
        gray = cv2.resize(
            gray, (target_size, target_size), interpolation=cv2.INTER_LINEAR
        )
    return gray


def build_all_datasets(
    neu_dir: str | Path,
    severstal_dir: str | Path,
    xsdd_dir: str | Path,
    processed_dir: str | Path,
    max_sev_per_class: int = 200,
    max_xsdd_per_class: int = 200,
    seed: int = 42,
):
    neu_dir = Path(neu_dir)
    severstal_dir = Path(severstal_dir)
    xsdd_dir = Path(xsdd_dir)
    processed_dir = Path(processed_dir)
    manifest_dir = processed_dir / "manifests"
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------
    # 1. NEU-DET (1,800 ảnh gốc)
    # ---------------------------------------------------------
    neu_records = []
    neu_idx = 0
    for cls_name in CLASS_NAMES:
        paths = []
        for sub in ["train", "validation"]:
            paths.extend(sorted((neu_dir / sub / "images" / cls_name).glob("*.*")))
        for p in paths:
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            resized = pad_square_and_resize(gray, 224)
            out_name = f"neu_{cls_name}_{neu_idx:04d}.png"
            cv2.imwrite(str(processed_dir / "images/neu" / out_name), resized)
            neu_records.append(
                {
                    "image_path": f"images/neu/{out_name}",
                    "class_name": cls_name,
                    "label": CLASS_TO_IDX[cls_name],
                    "source": "neu",
                    "orig_id": f"neu_{neu_idx:04d}",
                    "is_aug": False,
                }
            )
            neu_idx += 1

    df_neu = pd.DataFrame(neu_records)
    df_neu_rest, df_test_neu = train_test_split(
        df_neu, test_size=0.20, stratify=df_neu["label"], random_state=seed
    )
    df_neu_train, df_neu_val = train_test_split(
        df_neu_rest, test_size=0.15, stratify=df_neu_rest["label"], random_state=seed
    )

    # ---------------------------------------------------------
    # 2. SEVERSTAL (Chỉ lấy ảnh ĐƠN NHÃN, component >= 256 px)
    # ---------------------------------------------------------
    df_csv = pd.read_csv(severstal_dir / "train.csv")
    cls_cnt = df_csv.groupby("ImageId")["ClassId"].nunique()
    single_ids = set(cls_cnt[cls_cnt == 1].index)
    df_single = df_csv[df_csv["ImageId"].isin(single_ids)].copy()

    sev_records = []
    for sev_cid, cls_name in SEVERSTAL_CLASS_MAP.items():
        sub = df_single[df_single["ClassId"] == sev_cid].copy()
        # Xáo trộn cố định bằng seed trước khi lấy max_sev_per_class ROI
        sub = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        count = 0
        for _, row in sub.iterrows():
            if count >= max_sev_per_class:
                break
            img_path = severstal_dir / "train_images" / row["ImageId"]
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            mask = rle_decode(row["EncodedPixels"], shape=gray.shape)
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )

            # Lọc các vùng lỗi diện tích >= 256 px, lấy vùng lớn nhất của ảnh đó
            valid_comps = []
            for comp_id in range(1, num_labels):
                x, y, w, h, area = stats[comp_id]
                if area >= 256 and w >= 16 and h >= 16:
                    valid_comps.append((area, int(x), int(y), int(w), int(h)))
            if not valid_comps:
                continue

            valid_comps.sort(reverse=True)  # lớn nhất lên đầu
            # Nếu Class 2 hơi ít thì có thể lấy tối đa 2 vùng tách biệt, còn lớp khác lấy 1 vùng/ảnh
            take_n = 2 if (sev_cid == 2 and len(valid_comps) >= 2) else 1
            for roi_i, (_, x, y, w, h) in enumerate(valid_comps[:take_n]):
                if count >= max_sev_per_class:
                    break
                patch = crop_square_reflect(gray, x, y, w, h, 224)
                stem = Path(row["ImageId"]).stem
                out_name = f"sev_{cls_name}_{stem}_{roi_i}.png"
                cv2.imwrite(str(processed_dir / "images/severstal" / out_name), patch)
                sev_records.append(
                    {
                        "image_path": f"images/severstal/{out_name}",
                        "class_name": cls_name,
                        "label": CLASS_TO_IDX[cls_name],
                        "source": "severstal",
                        "orig_id": f"sev_{stem}",  # Nhóm theo ảnh gốc để chống rò rỉ
                        "is_aug": False,
                    }
                )
                count += 1

    # ---------------------------------------------------------
    # 3. X-SDD (2 lớp bù: inclusion & rolled-in_scale)
    # ---------------------------------------------------------
    xsdd_records = []

    # 3a. slag inclusion -> inclusion
    slag_paths = sorted((xsdd_dir / "slag inclusion").glob("*.*"))
    slag_idx = rng.permutation(len(slag_paths))[:max_xsdd_per_class]
    for i, idx in enumerate(slag_idx):
        p = slag_paths[int(idx)]
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        img_224 = pad_square_and_resize(gray, 224)
        out_name = f"xsdd_inclusion_{i:04d}.png"
        cv2.imwrite(str(processed_dir / "images/xsdd" / out_name), img_224)
        xsdd_records.append(
            {
                "image_path": f"images/xsdd/{out_name}",
                "class_name": "inclusion",
                "label": CLASS_TO_IDX["inclusion"],
                "source": "xsdd",
                "orig_id": f"xsdd_inc_{p.stem}",
                "is_aug": False,
            }
        )

    # 3b. oxide scale of plate system (hết 63 ảnh) + oxide scale of temperature system (bù đủ 200)
    plate_paths = sorted((xsdd_dir / "oxide scale of plate system").glob("*.*"))
    temp_paths = sorted((xsdd_dir / "oxide scale of temperature system").glob("*.*"))
    need_temp = max(0, max_xsdd_per_class - len(plate_paths))
    temp_idx = rng.permutation(len(temp_paths))[:need_temp]
    oxide_paths = plate_paths + [temp_paths[int(idx)] for idx in temp_idx]

    for i, p in enumerate(oxide_paths):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        img_224 = pad_square_and_resize(gray, 224)
        out_name = f"xsdd_rolled-in_scale_{i:04d}.png"
        cv2.imwrite(str(processed_dir / "images/xsdd" / out_name), img_224)
        xsdd_records.append(
            {
                "image_path": f"images/xsdd/{out_name}",
                "class_name": "rolled-in_scale",
                "label": CLASS_TO_IDX["rolled-in_scale"],
                "source": "xsdd",
                "orig_id": f"xsdd_oxi_{p.parent.name[:5]}_{p.stem}",
                "is_aug": False,
            }
        )

    # ---------------------------------------------------------
    # 4. Chia tập Test_Enriched (20%) & Train/Val (85/15) theo orig_id
    # ---------------------------------------------------------
    df_enr = pd.DataFrame(sev_records + xsdd_records)
    df_enr["strat_key"] = df_enr["class_name"] + "_" + df_enr["source"]

    # Chia trên danh sách orig_id duy nhất để 2 ROI cùng 1 tấm thép không bao giờ tách sang Train và Test
    unique_groups = df_enr[["orig_id", "strat_key"]].drop_duplicates(subset=["orig_id"])
    g_rest, g_test = train_test_split(
        unique_groups,
        test_size=0.20,
        stratify=unique_groups["strat_key"],
        random_state=seed,
    )
    g_train, g_val = train_test_split(
        g_rest, test_size=0.15, stratify=g_rest["strat_key"], random_state=seed
    )

    df_test_enr = df_enr[df_enr["orig_id"].isin(g_test["orig_id"])].drop(
        columns=["strat_key"]
    )
    df_enr_train = df_enr[df_enr["orig_id"].isin(g_train["orig_id"])].drop(
        columns=["strat_key"]
    )
    df_enr_val = df_enr[df_enr["orig_id"].isin(g_val["orig_id"])].drop(
        columns=["strat_key"]
    )

    df_train_raw = pd.concat([df_neu_train, df_enr_train], ignore_index=True)
    df_val = pd.concat([df_neu_val, df_enr_val], ignore_index=True)

    # ---------------------------------------------------------
    # 5. Xoay / lật CHỈ trên tập train_raw bằng BORDER_REFLECT_101
    # ---------------------------------------------------------
    aug_records = df_train_raw.to_dict(orient="records")
    for row in df_train_raw.itertuples():
        src_path = processed_dir / row.image_path
        gray = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
        stem = Path(row.image_path).stem
        for op in AUG_OPS:
            aug_img = augment_image_reflect(gray, op)
            out_name = f"{stem}_{op}.png"
            cv2.imwrite(str(processed_dir / "images/aug" / out_name), aug_img)
            aug_records.append(
                {
                    "image_path": f"images/aug/{out_name}",
                    "class_name": row.class_name,
                    "label": row.label,
                    "source": row.source,
                    "orig_id": row.orig_id,
                    "is_aug": True,
                }
            )

    df_train_aug = pd.DataFrame(aug_records)

    # Lưu toàn bộ 5 file manifest chuẩn
    df_train_raw.to_csv(manifest_dir / "train_raw.csv", index=False)
    df_train_aug.to_csv(manifest_dir / "train_aug.csv", index=False)
    df_val.to_csv(manifest_dir / "val.csv", index=False)
    df_test_neu.to_csv(manifest_dir / "test_neu_clean.csv", index=False)
    df_test_enr.to_csv(manifest_dir / "test_enriched.csv", index=False)

    return {
        "train_raw": df_train_raw,
        "train_aug": df_train_aug,
        "val": df_val,
        "test_neu_clean": df_test_neu,
        "test_enriched": df_test_enr,
    }
