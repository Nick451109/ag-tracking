from pathlib import Path
from PIL import Image
import shutil
import math

# =========================
# CONFIG
# =========================

SEQ_NAME = "seq008"

SEQ_DIR = Path("data/CacaoMOT/MOT") / SEQ_NAME
IMG_DIR = SEQ_DIR / "img"
GT_PATH = SEQ_DIR / "gt" / "gt.txt"

MIN_BOX_SIZE = 1

# =========================
# LOAD IMAGES
# =========================

image_files = sorted(
    list(IMG_DIR.glob("*.jpg")) +
    list(IMG_DIR.glob("*.jpeg")) +
    list(IMG_DIR.glob("*.png"))
)

if not image_files:
    raise FileNotFoundError(f"No se encontraron imágenes en: {IMG_DIR}")

frame_to_image = {i + 1: img_path for i, img_path in enumerate(image_files)}

# =========================
# BACKUP
# =========================

backup_path = GT_PATH.with_name("gt_backup_before_frcnn_clean.txt")
shutil.copy2(GT_PATH, backup_path)

print(f"Backup creado en: {backup_path}")

# =========================
# CLEAN GT
# =========================

valid_lines = []
removed_lines = []

with open(GT_PATH, "r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        original_line = line.strip()

        if not original_line:
            continue

        parts = original_line.split(",")

        if len(parts) < 9:
            removed_lines.append((line_number, "BAD_COLUMNS", original_line))
            continue

        try:
            frame_id = int(float(parts[0]))
            obj_id = int(float(parts[1]))

            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])

        except Exception as e:
            removed_lines.append((line_number, f"PARSE_ERROR: {e}", original_line))
            continue

        img_path = frame_to_image.get(frame_id)

        if img_path is None:
            removed_lines.append((line_number, "FRAME_WITHOUT_IMAGE", original_line))
            continue

        with Image.open(img_path) as img:
            img_w, img_h = img.size

        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h

        reasons = []

        # Regla 1: w/h original no puede ser <= 0
        if w <= 0 or h <= 0:
            reasons.append("NON_POSITIVE_WH")

        # Regla 2: la caja no puede estar completamente fuera del frame
        if x1 >= img_w or y1 >= img_h or x2 <= 0 or y2 <= 0:
            reasons.append("FULLY_OUTSIDE_IMAGE")

        # Regla 3: clipping contra la imagen no puede colapsar la caja
        clip_x1 = max(0.0, min(x1, float(img_w)))
        clip_y1 = max(0.0, min(y1, float(img_h)))
        clip_x2 = max(0.0, min(x2, float(img_w)))
        clip_y2 = max(0.0, min(y2, float(img_h)))

        clip_w = clip_x2 - clip_x1
        clip_h = clip_y2 - clip_y1

        if clip_w <= 0 or clip_h <= 0:
            reasons.append("COLLAPSES_AFTER_CLIPPING")

        # Regla 4: después de redondear tampoco puede colapsar
        round_x1 = int(math.floor(clip_x1))
        round_y1 = int(math.floor(clip_y1))
        round_x2 = int(math.ceil(clip_x2))
        round_y2 = int(math.ceil(clip_y2))

        round_w = round_x2 - round_x1
        round_h = round_y2 - round_y1

        if round_w < MIN_BOX_SIZE or round_h < MIN_BOX_SIZE:
            reasons.append("COLLAPSES_AFTER_INT_ROUNDING")

        if reasons:
            removed_lines.append((line_number, "|".join(reasons), original_line))
            continue

        # Si es válida, se conserva tal como estaba
        valid_lines.append(original_line)

# =========================
# WRITE CLEAN GT
# =========================

with open(GT_PATH, "w", encoding="utf-8") as f:
    for line in valid_lines:
        f.write(line + "\n")

# =========================
# REPORT
# =========================

print("===================================")
print(f"GT original: {GT_PATH}")
print(f"Anotaciones conservadas: {len(valid_lines)}")
print(f"Anotaciones eliminadas: {len(removed_lines)}")
print("===================================")

if removed_lines:
    print("\nPrimeras anotaciones eliminadas:")
    for line_number, reason, original_line in removed_lines[:30]:
        print(f"Línea {line_number}: {reason}")
        print(f"  {original_line}")