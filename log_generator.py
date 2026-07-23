from pathlib import Path
from collections import defaultdict
from PIL import Image
import cv2
import numpy as np
import math
import csv
from datetime import datetime

# =========================
# CONFIG
# =========================

SEQ_NAME = "seq008"

SEQ_DIR = Path("data/CacaoMOT/MOT") / SEQ_NAME
IMG_DIR = SEQ_DIR / "img"
GT_PATH = SEQ_DIR / "gt" / "gt.txt"

# Log de depuración. Se escribe mientras vas pasando frames.
LOG_PATH = SEQ_DIR / "gt_training_debug_log.csv"

# Si True, el log se reinicia cada vez que corres el visualizador.
# Si False, agrega nuevas filas al final.
RESET_LOG_ON_START = True

# Si True, no repite en el log un frame que ya viste.
# Si presionas "b" y vuelves al frame, no lo vuelve a escribir.
LOG_EACH_FRAME_ONLY_ONCE = True

# Padding extra alrededor del frame para ver cajas fuera de imagen
BASE_PADDING = 80

# Si una anotación está muy fuera del frame, el canvas puede crecer mucho.
# Puedes limitarlo si se vuelve incómodo.
MAX_AUTO_PADDING = 1200

# Mostrar texto sobre cada bbox
SHOW_LABELS = True

# Escala de visualización. Usa 1.0 para tamaño real.
DISPLAY_SCALE = 0.9

# =========================
# INVALIDITY REASONS
# =========================

INVALIDITY_HEADER = [
    "# Cacao MOT GT training debug log",
    "#",
    "# Objetivo:",
    "#   Registrar, frame por frame, el estado de cada anotación mientras se visualiza.",
    "#   Esto sirve para detectar por qué Faster R-CNN/Tracktor puede rechazar una bbox.",
    "#",
    "# Motivos por los que una anotación se considera INVÁLIDA para entrenar Faster R-CNN:",
    "#   1. NON_POSITIVE_WH:",
    "#      La anotación original tiene w <= 0 o h <= 0.",
    "#   2. FULLY_OUTSIDE_IMAGE:",
    "#      La bbox está completamente fuera del frame real.",
    "#   3. COLLAPSES_AFTER_CLIPPING:",
    "#      La bbox tenía área en el GT, pero al recortarla contra los límites de la imagen queda con ancho o alto 0.",
    "#   4. COLLAPSES_AFTER_INT_ROUNDING:",
    "#      La bbox conserva área en float, pero al pasarla a coordenadas enteras queda con ancho o alto 0.",
    "#   5. FRAME_WITHOUT_IMAGE:",
    "#      El frame_id de la anotación no tiene imagen asociada.",
    "#   6. PARSE_ERROR_OR_BAD_COLUMNS:",
    "#      La línea del gt.txt no tiene formato MOT válido o no se pudo convertir numéricamente.",
    "#",
    "# Estados usados en visualización:",
    "#   GREEN / INSIDE_VALID:",
    "#      Bbox dentro del frame y válida.",
    "#   YELLOW / OUTSIDE_BUT_CLIPS_VALID:",
    "#      Bbox se sale parcialmente del frame, pero sigue teniendo área válida después de clipping.",
    "#      No siempre rompe el entrenamiento, pero conviene revisarla.",
    "#   RED / INVALID_FOR_TRAINING:",
    "#      Bbox inválida para entrenar, porque puede producir x2 <= x1 o y2 <= y1.",
    "#",
    "# Nota:",
    "#   Faster R-CNN entrena con formato [x1, y1, x2, y2], no con [x, y, w, h].",
    "#   Por eso una anotación con w/h positivo en MOT puede volverse inválida después de clipping, escalado o redondeo.",
    "#",
]

CSV_COLUMNS = [
    "timestamp",
    "seq_name",
    "frame_id",
    "image_name",
    "image_width",
    "image_height",
    "line_number",
    "obj_id",
    "class",
    "visibility",
    "status",
    "color",
    "reasons",
    "x",
    "y",
    "w",
    "h",
    "x1",
    "y1",
    "x2",
    "y2",
    "clip_x1",
    "clip_y1",
    "clip_x2",
    "clip_y2",
    "clip_w",
    "clip_h",
    "round_x1",
    "round_y1",
    "round_x2",
    "round_y2",
    "round_w",
    "round_h",
    "outside_left",
    "outside_top",
    "outside_right",
    "outside_bottom",
    "raw_line"
]

# =========================
# LOGGING HELPERS
# =========================

def init_log():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if RESET_LOG_ON_START else "a"

    write_header = True
    if not RESET_LOG_ON_START and LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
        write_header = False

    with open(LOG_PATH, mode, encoding="utf-8", newline="") as f:
        if write_header:
            for line in INVALIDITY_HEADER:
                f.write(line + "\n")
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()

    print(f"Log activo en: {LOG_PATH}")


def append_log_rows(rows):
    if not rows:
        return

    with open(LOG_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        for row in rows:
            writer.writerow(row)


def classify_box_for_training(box, img_w, img_h):
    """
    Clasifica una bbox MOT [x, y, w, h] respecto al frame real.

    Devuelve:
        status: INSIDE_VALID, OUTSIDE_BUT_CLIPS_VALID, INVALID_FOR_TRAINING
        color_name: GREEN, YELLOW, RED
        bgr_color: color OpenCV
        reasons: lista de motivos
        geom: diccionario con coordenadas derivadas
    """
    x = float(box["x"])
    y = float(box["y"])
    w = float(box["w"])
    h = float(box["h"])

    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h

    reasons = []

    outside_left = x1 < 0
    outside_top = y1 < 0
    outside_right = x2 > img_w
    outside_bottom = y2 > img_h

    outside = outside_left or outside_top or outside_right or outside_bottom

    if w <= 0 or h <= 0:
        reasons.append("NON_POSITIVE_WH")

    fully_outside = (
        x1 >= img_w or
        y1 >= img_h or
        x2 <= 0 or
        y2 <= 0
    )

    if fully_outside:
        reasons.append("FULLY_OUTSIDE_IMAGE")

    # Clipping contra límites reales del frame
    clip_x1 = max(0.0, min(x1, float(img_w)))
    clip_y1 = max(0.0, min(y1, float(img_h)))
    clip_x2 = max(0.0, min(x2, float(img_w)))
    clip_y2 = max(0.0, min(y2, float(img_h)))

    clip_w = clip_x2 - clip_x1
    clip_h = clip_y2 - clip_y1

    if clip_w <= 0 or clip_h <= 0:
        reasons.append("COLLAPSES_AFTER_CLIPPING")

    # Redondeo similar al usado para dibujar y muy cercano a lo que suele pasar
    # antes de alimentar modelos que esperan coordenadas enteras.
    round_x1 = int(round(clip_x1))
    round_y1 = int(round(clip_y1))
    round_x2 = int(round(clip_x2))
    round_y2 = int(round(clip_y2))

    round_w = round_x2 - round_x1
    round_h = round_y2 - round_y1

    if round_w <= 0 or round_h <= 0:
        reasons.append("COLLAPSES_AFTER_INT_ROUNDING")

    invalid_reasons = {
        "NON_POSITIVE_WH",
        "FULLY_OUTSIDE_IMAGE",
        "COLLAPSES_AFTER_CLIPPING",
        "COLLAPSES_AFTER_INT_ROUNDING",
        "FRAME_WITHOUT_IMAGE",
        "PARSE_ERROR_OR_BAD_COLUMNS",
    }

    is_invalid = any(reason in invalid_reasons for reason in reasons)

    if is_invalid:
        status = "INVALID_FOR_TRAINING"
        color_name = "RED"
        bgr_color = (0, 0, 255)
    elif outside:
        status = "OUTSIDE_BUT_CLIPS_VALID"
        color_name = "YELLOW"
        bgr_color = (0, 255, 255)
        reasons.append("PARTIALLY_OUTSIDE_IMAGE")
    else:
        status = "INSIDE_VALID"
        color_name = "GREEN"
        bgr_color = (0, 255, 0)
        reasons.append("OK")

    geom = {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "clip_x1": clip_x1,
        "clip_y1": clip_y1,
        "clip_x2": clip_x2,
        "clip_y2": clip_y2,
        "clip_w": clip_w,
        "clip_h": clip_h,
        "round_x1": round_x1,
        "round_y1": round_y1,
        "round_x2": round_x2,
        "round_y2": round_y2,
        "round_w": round_w,
        "round_h": round_h,
        "outside_left": outside_left,
        "outside_top": outside_top,
        "outside_right": outside_right,
        "outside_bottom": outside_bottom,
    }

    return status, color_name, bgr_color, reasons, geom


def make_log_row(
    frame_id,
    img_path,
    img_w,
    img_h,
    box,
    status,
    color_name,
    reasons,
    geom
):
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seq_name": SEQ_NAME,
        "frame_id": frame_id,
        "image_name": img_path.name if img_path is not None else "",
        "image_width": img_w,
        "image_height": img_h,
        "line_number": box.get("line_number", ""),
        "obj_id": box.get("obj_id", ""),
        "class": box.get("cls", ""),
        "visibility": box.get("visibility", ""),
        "status": status,
        "color": color_name,
        "reasons": "|".join(reasons),
        "x": box.get("x", ""),
        "y": box.get("y", ""),
        "w": box.get("w", ""),
        "h": box.get("h", ""),
        "x1": geom.get("x1", ""),
        "y1": geom.get("y1", ""),
        "x2": geom.get("x2", ""),
        "y2": geom.get("y2", ""),
        "clip_x1": geom.get("clip_x1", ""),
        "clip_y1": geom.get("clip_y1", ""),
        "clip_x2": geom.get("clip_x2", ""),
        "clip_y2": geom.get("clip_y2", ""),
        "clip_w": geom.get("clip_w", ""),
        "clip_h": geom.get("clip_h", ""),
        "round_x1": geom.get("round_x1", ""),
        "round_y1": geom.get("round_y1", ""),
        "round_x2": geom.get("round_x2", ""),
        "round_y2": geom.get("round_y2", ""),
        "round_w": geom.get("round_w", ""),
        "round_h": geom.get("round_h", ""),
        "outside_left": geom.get("outside_left", ""),
        "outside_top": geom.get("outside_top", ""),
        "outside_right": geom.get("outside_right", ""),
        "outside_bottom": geom.get("outside_bottom", ""),
        "raw_line": box.get("raw", "")
    }


# =========================
# INIT LOG
# =========================

init_log()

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

print(f"Imágenes encontradas: {len(image_files)}")

# MOT frame_id empieza en 1
frame_to_image = {i + 1: img_path for i, img_path in enumerate(image_files)}

# =========================
# LOAD GT
# =========================

gt_by_frame = defaultdict(list)
parse_issue_rows = []

with open(GT_PATH, "r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        raw_line = line.rstrip("\n")
        line = line.strip()

        if not line:
            continue

        parts = line.split(",")

        if len(parts) < 9:
            print(f"[WARNING] Línea {line_number} ignorada, columnas insuficientes: {line}")

            parse_issue_rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "seq_name": SEQ_NAME,
                "frame_id": "",
                "image_name": "",
                "image_width": "",
                "image_height": "",
                "line_number": line_number,
                "obj_id": "",
                "class": "",
                "visibility": "",
                "status": "INVALID_FOR_TRAINING",
                "color": "RED",
                "reasons": "PARSE_ERROR_OR_BAD_COLUMNS",
                "x": "",
                "y": "",
                "w": "",
                "h": "",
                "x1": "",
                "y1": "",
                "x2": "",
                "y2": "",
                "clip_x1": "",
                "clip_y1": "",
                "clip_x2": "",
                "clip_y2": "",
                "clip_w": "",
                "clip_h": "",
                "round_x1": "",
                "round_y1": "",
                "round_x2": "",
                "round_y2": "",
                "round_w": "",
                "round_h": "",
                "outside_left": "",
                "outside_top": "",
                "outside_right": "",
                "outside_bottom": "",
                "raw_line": raw_line
            })
            continue

        try:
            frame_id = int(float(parts[0]))
            obj_id = int(float(parts[1]))

            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])

            conf = float(parts[6])
            cls = int(float(parts[7]))
            visibility = float(parts[8])

        except Exception as e:
            print(f"[WARNING] Línea {line_number} ignorada por error: {e}")
            print(line)

            parse_issue_rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "seq_name": SEQ_NAME,
                "frame_id": "",
                "image_name": "",
                "image_width": "",
                "image_height": "",
                "line_number": line_number,
                "obj_id": "",
                "class": "",
                "visibility": "",
                "status": "INVALID_FOR_TRAINING",
                "color": "RED",
                "reasons": f"PARSE_ERROR_OR_BAD_COLUMNS:{e}",
                "x": "",
                "y": "",
                "w": "",
                "h": "",
                "x1": "",
                "y1": "",
                "x2": "",
                "y2": "",
                "clip_x1": "",
                "clip_y1": "",
                "clip_x2": "",
                "clip_y2": "",
                "clip_w": "",
                "clip_h": "",
                "round_x1": "",
                "round_y1": "",
                "round_x2": "",
                "round_y2": "",
                "round_w": "",
                "round_h": "",
                "outside_left": "",
                "outside_top": "",
                "outside_right": "",
                "outside_bottom": "",
                "raw_line": raw_line
            })
            continue

        gt_by_frame[frame_id].append({
            "line_number": line_number,
            "frame_id": frame_id,
            "obj_id": obj_id,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "conf": conf,
            "cls": cls,
            "visibility": visibility,
            "raw": line
        })

append_log_rows(parse_issue_rows)

print(f"Frames con anotaciones: {len(gt_by_frame)}")
if parse_issue_rows:
    print(f"[WARNING] Líneas con error de parseo registradas en log: {len(parse_issue_rows)}")

# =========================
# COMPUTE AUTO PADDING
# =========================

left_pad = BASE_PADDING
right_pad = BASE_PADDING
top_pad = BASE_PADDING
bottom_pad = BASE_PADDING

bad_boxes = []

for frame_id, boxes in gt_by_frame.items():
    img_path = frame_to_image.get(frame_id)

    if img_path is None:
        bad_boxes.append((frame_id, "Frame sin imagen asociada", None))
        continue

    with Image.open(img_path) as img:
        img_w, img_h = img.size

    for box in boxes:
        x1 = box["x"]
        y1 = box["y"]
        x2 = box["x"] + box["w"]
        y2 = box["y"] + box["h"]

        status, color_name, bgr_color, reasons, geom = classify_box_for_training(box, img_w, img_h)

        if status == "INVALID_FOR_TRAINING":
            bad_boxes.append((frame_id, "|".join(reasons), box))

        # Cuánto se sale por cada lado
        left_overflow = max(0, int(math.ceil(-x1)))
        top_overflow = max(0, int(math.ceil(-y1)))
        right_overflow = max(0, int(math.ceil(x2 - img_w)))
        bottom_overflow = max(0, int(math.ceil(y2 - img_h)))

        left_pad = max(left_pad, left_overflow + BASE_PADDING)
        top_pad = max(top_pad, top_overflow + BASE_PADDING)
        right_pad = max(right_pad, right_overflow + BASE_PADDING)
        bottom_pad = max(bottom_pad, bottom_overflow + BASE_PADDING)

# Evitar canvas excesivamente enorme
left_pad = min(left_pad, MAX_AUTO_PADDING)
top_pad = min(top_pad, MAX_AUTO_PADDING)
right_pad = min(right_pad, MAX_AUTO_PADDING)
bottom_pad = min(bottom_pad, MAX_AUTO_PADDING)

print("Padding usado:")
print(f"  left={left_pad}, top={top_pad}, right={right_pad}, bottom={bottom_pad}")

if bad_boxes:
    print(f"[WARNING] Cajas inválidas para entrenamiento detectadas: {len(bad_boxes)}")
    for item in bad_boxes[:10]:
        frame_id, reason, box = item
        print(f"  Frame {frame_id}: {reason}")
        if box is not None:
            print(f"    {box['raw']}")

# =========================
# VISUALIZATION
# =========================

current_index = 0
logged_frames = set()

print("\nControles:")
print("  Cualquier tecla: siguiente frame")
print("  b: frame anterior")
print("  q o ESC: salir")
print("  s: guardar frame visualizado actual")
print("\nLog:")
print(f"  {LOG_PATH}")
print("  Se escribe al visualizar cada frame.")

while True:
    frame_id = current_index + 1
    img_path = frame_to_image[frame_id]

    img_bgr = cv2.imread(str(img_path))

    if img_bgr is None:
        print(f"[WARNING] No se pudo leer imagen: {img_path}")
        current_index += 1
        if current_index >= len(image_files):
            break
        continue

    img_h, img_w = img_bgr.shape[:2]

    canvas_h = img_h + top_pad + bottom_pad
    canvas_w = img_w + left_pad + right_pad

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = (35, 35, 35)

    # Pegar imagen original dentro del canvas
    y_offset = top_pad
    x_offset = left_pad

    canvas[y_offset:y_offset + img_h, x_offset:x_offset + img_w] = img_bgr

    # Dibujar borde real del frame
    cv2.rectangle(
        canvas,
        (x_offset, y_offset),
        (x_offset + img_w - 1, y_offset + img_h - 1),
        (255, 255, 255),
        2
    )

    boxes = gt_by_frame.get(frame_id, [])

    green_count = 0
    yellow_count = 0
    red_count = 0

    frame_log_rows = []
    invalid_short_lines = []

    for box in boxes:
        status, color_name, color, reasons, geom = classify_box_for_training(box, img_w, img_h)

        if color_name == "RED":
            red_count += 1
        elif color_name == "YELLOW":
            yellow_count += 1
        else:
            green_count += 1

        # Dibujar usando coordenadas originales, no clipped,
        # para que se vea si se sale del frame.
        x1 = int(round(box["x"])) + x_offset
        y1 = int(round(box["y"])) + y_offset
        x2 = int(round(box["x"] + box["w"])) + x_offset
        y2 = int(round(box["y"] + box["h"])) + y_offset

        obj_id = box["obj_id"]
        cls = box["cls"]
        visibility = box["visibility"]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        if SHOW_LABELS:
            label = f"id:{obj_id} c:{cls} v:{visibility:.2f} {status}"

            text_x = x1
            text_y = y1 - 6

            if text_y < 15:
                text_y = y1 + 18

            cv2.putText(
                canvas,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

        row = make_log_row(
            frame_id=frame_id,
            img_path=img_path,
            img_w=img_w,
            img_h=img_h,
            box=box,
            status=status,
            color_name=color_name,
            reasons=reasons,
            geom=geom
        )
        frame_log_rows.append(row)

        if status == "INVALID_FOR_TRAINING":
            invalid_short_lines.append(
                f"line {box['line_number']} id {obj_id}: {'|'.join(reasons)}"
            )

    # Escribir log mientras se avanza por los frames
    should_log_frame = True
    if LOG_EACH_FRAME_ONLY_ONCE and frame_id in logged_frames:
        should_log_frame = False

    if should_log_frame:
        append_log_rows(frame_log_rows)
        logged_frames.add(frame_id)

        print(
            f"[LOG] frame {frame_id:06d} | "
            f"green={green_count} yellow={yellow_count} red={red_count} | "
            f"rows_written={len(frame_log_rows)}"
        )

        if invalid_short_lines:
            print("      invalid:")
            for msg in invalid_short_lines[:10]:
                print(f"      - {msg}")
            if len(invalid_short_lines) > 10:
                print(f"      ... {len(invalid_short_lines) - 10} más")

    # Info superior
    info = (
        f"{SEQ_NAME} | frame {frame_id}/{len(image_files)} | "
        f"boxes: {len(boxes)} | image: {img_w}x{img_h}"
    )

    counter_info = (
        f"GREEN valid: {green_count} | "
        f"YELLOW outside-valid: {yellow_count} | "
        f"RED invalid-train: {red_count}"
    )

    log_info = f"log: {LOG_PATH.name}"

    cv2.putText(
        canvas,
        info,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    counter_color = (0, 0, 255) if red_count > 0 else ((0, 255, 255) if yellow_count > 0 else (255, 255, 255))

    cv2.putText(
        canvas,
        counter_info,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        counter_color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        log_info,
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    legend1 = "white border = real image frame | green = valid | yellow = outside but valid after clipping | red = invalid for training"
    cv2.putText(
        canvas,
        legend1,
        (20, canvas_h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    if DISPLAY_SCALE != 1.0:
        display = cv2.resize(
            canvas,
            None,
            fx=DISPLAY_SCALE,
            fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_AREA
        )
    else:
        display = canvas

    cv2.imshow("Cacao MOT GT Viewer", display)

    key = cv2.waitKey(0) & 0xFF

    if key == ord("q") or key == 27:
        break

    elif key == ord("b"):
        current_index = max(0, current_index - 1)

    elif key == ord("s"):
        save_path = f"debug_{SEQ_NAME}_frame_{frame_id:06d}.jpg"
        cv2.imwrite(save_path, canvas)
        print(f"Guardado: {save_path}")

    else:
        current_index += 1
        if current_index >= len(image_files):
            print("Fin de la secuencia.")
            break

cv2.destroyAllWindows()

print("\nVisualización terminada.")
print(f"Log generado en: {LOG_PATH}")
