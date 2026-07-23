from pathlib import Path
from collections import defaultdict
from PIL import Image
import cv2
import numpy as np
import csv
import math

# =========================
# CONFIG
# =========================

SEQ_NAME = "seq008"

SEQ_DIR = Path("data/CacaoMOT/MOT") / SEQ_NAME
IMG_DIR = SEQ_DIR / "img"
GT_PATH = SEQ_DIR / "gt" / "gt.txt"

PRED_ROOT = Path("output/CacaoMOT/MOT/trackers")

# Trackers que quieres comparar.
# El script ignora automáticamente los que no existan.
TRACKERS = ["agt", "bytetrack"]

# Tracker inicial
CURRENT_TRACKER_INDEX = 0

# Umbral IoU para considerar una predicción como match con GT
IOU_MATCH_THRESH = 0.50

# Padding para ver cajas fuera del frame
BASE_PADDING = 80
MAX_AUTO_PADDING = 1200

# Mostrar etiquetas sobre cajas
SHOW_LABELS = True

# Escala de visualización
DISPLAY_SCALE = 0.9

# Log generado mientras pasas frames
LOG_PATH = Path("output/CacaoMOT/MOT") / f"gt_pred_debug_{SEQ_NAME}.csv"

# Si es False, cada frame-tracker se escribe solo una vez en el log.
# Si es True, escribe cada vez que vuelves a pasar por ese frame.
LOG_REVISITS = False

# =========================
# COLORS BGR
# =========================

# Visualización simplificada:
# VERDE   = cacao real encontrado correctamente
# NARANJA = cacao real no encontrado
# ROJO    = predicción falsa del tracker

COLOR_MATCH = (0, 255, 0)          # verde
COLOR_FN = (0, 165, 255)           # naranja
COLOR_FP = (0, 0, 255)             # rojo
COLOR_FRAME = (255, 255, 255)      # blanco
COLOR_TEXT = (255, 255, 255)       # blanco
COLOR_BG = (35, 35, 35)            # gris oscuro

# =========================
# UTILS
# =========================

def load_image_files(img_dir):
    image_files = sorted(
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png"))
    )

    if not image_files:
        raise FileNotFoundError(f"No se encontraron imágenes en: {img_dir}")

    return image_files


def parse_mot_file(path, is_gt=True):
    """
    Lee archivos MOT:
    frame,id,x,y,w,h,score,class,visibility,...

    Para GT:
      score = conf
      class = class
      visibility = visibility

    Para pred:
      score = columna 7 si existe, si no 1.0
      class = columna 8 si existe, si no -1
      visibility = columna 9 si existe, si no -1
    """
    data_by_frame = defaultdict(list)

    if not path.exists():
        print(f"[WARNING] No existe archivo: {path}")
        return data_by_frame

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()

            if not raw:
                continue

            parts = raw.split(",")

            if len(parts) < 6:
                print(f"[WARNING] Línea {line_number} ignorada en {path}: columnas insuficientes")
                print(raw)
                continue

            try:
                frame_id = int(float(parts[0]))
                obj_id = int(float(parts[1]))

                x = float(parts[2])
                y = float(parts[3])
                w = float(parts[4])
                h = float(parts[5])

                score = float(parts[6]) if len(parts) > 6 else 1.0
                cls = int(float(parts[7])) if len(parts) > 7 else -1
                visibility = float(parts[8]) if len(parts) > 8 else -1.0

            except Exception as e:
                print(f"[WARNING] Línea {line_number} ignorada en {path}: {e}")
                print(raw)
                continue

            item = {
                "line_number": line_number,
                "frame_id": frame_id,
                "obj_id": obj_id,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "score": score,
                "cls": cls,
                "visibility": visibility,
                "raw": raw,
                "source": "gt" if is_gt else "pred"
            }

            data_by_frame[frame_id].append(item)

    return data_by_frame


def box_xywh_to_xyxy(box):
    x1 = box["x"]
    y1 = box["y"]
    x2 = box["x"] + box["w"]
    y2 = box["y"] + box["h"]

    return x1, y1, x2, y2


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


def greedy_match(gt_boxes, pred_boxes, iou_thresh):
    """
    Matching greedy por IoU.

    Devuelve:
      matches: list de dicts {gt_idx, pred_idx, iou}
      unmatched_gt: set de índices de GT no encontrados
      unmatched_pred: set de índices de predicciones falsas
    """
    candidates = []

    for gi, gt in enumerate(gt_boxes):
        gt_xyxy = box_xywh_to_xyxy(gt)

        for pi, pred in enumerate(pred_boxes):
            pred_xyxy = box_xywh_to_xyxy(pred)
            iou = iou_xyxy(gt_xyxy, pred_xyxy)

            if iou >= iou_thresh:
                candidates.append((iou, gi, pi))

    candidates.sort(reverse=True, key=lambda x: x[0])

    matched_gt = set()
    matched_pred = set()
    matches = []

    for iou, gi, pi in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue

        matched_gt.add(gi)
        matched_pred.add(pi)

        matches.append({
            "gt_idx": gi,
            "pred_idx": pi,
            "iou": iou
        })

    unmatched_gt = set(range(len(gt_boxes))) - matched_gt
    unmatched_pred = set(range(len(pred_boxes))) - matched_pred

    return matches, unmatched_gt, unmatched_pred


def compute_padding(frame_to_image, gt_by_frame, pred_by_tracker):
    left_pad = BASE_PADDING
    right_pad = BASE_PADDING
    top_pad = BASE_PADDING
    bottom_pad = BASE_PADDING

    all_sources = [gt_by_frame]
    all_sources.extend(pred_by_tracker.values())

    for source in all_sources:
        for frame_id, boxes in source.items():
            img_path = frame_to_image.get(frame_id)

            if img_path is None:
                continue

            with Image.open(img_path) as img:
                img_w, img_h = img.size

            for box in boxes:
                x1, y1, x2, y2 = box_xywh_to_xyxy(box)

                left_overflow = max(0, int(math.ceil(-x1)))
                top_overflow = max(0, int(math.ceil(-y1)))
                right_overflow = max(0, int(math.ceil(x2 - img_w)))
                bottom_overflow = max(0, int(math.ceil(y2 - img_h)))

                left_pad = max(left_pad, left_overflow + BASE_PADDING)
                top_pad = max(top_pad, top_overflow + BASE_PADDING)
                right_pad = max(right_pad, right_overflow + BASE_PADDING)
                bottom_pad = max(bottom_pad, bottom_overflow + BASE_PADDING)

    left_pad = min(left_pad, MAX_AUTO_PADDING)
    top_pad = min(top_pad, MAX_AUTO_PADDING)
    right_pad = min(right_pad, MAX_AUTO_PADDING)
    bottom_pad = min(bottom_pad, MAX_AUTO_PADDING)

    return left_pad, top_pad, right_pad, bottom_pad


def draw_box(canvas, box, x_offset, y_offset, color, thickness, label=None):
    x1 = int(round(box["x"])) + x_offset
    y1 = int(round(box["y"])) + y_offset
    x2 = int(round(box["x"] + box["w"])) + x_offset
    y2 = int(round(box["y"] + box["h"])) + y_offset

    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

    if label is not None and SHOW_LABELS:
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


def init_log(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "Debug log for GT vs predictions visualization",
            "MATCH = prediction matched to GT using IoU threshold",
            "FP = prediction without GT match",
            "FN = GT without prediction match",
            "This log is written only for frames visited in the viewer"
        ])

        writer.writerow([
            "frame_id",
            "image_name",
            "tracker",
            "row_type",
            "gt_id",
            "pred_id",
            "iou",
            "gt_x",
            "gt_y",
            "gt_w",
            "gt_h",
            "pred_x",
            "pred_y",
            "pred_w",
            "pred_h",
            "pred_score",
            "gt_line_number",
            "pred_line_number",
            "gt_raw",
            "pred_raw"
        ])


def append_frame_log(
    log_path,
    frame_id,
    image_name,
    tracker_name,
    gt_boxes,
    pred_boxes,
    matches,
    unmatched_gt,
    unmatched_pred
):
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # MATCH rows
        for m in matches:
            gt = gt_boxes[m["gt_idx"]]
            pred = pred_boxes[m["pred_idx"]]

            writer.writerow([
                frame_id,
                image_name,
                tracker_name,
                "MATCH",
                gt["obj_id"],
                pred["obj_id"],
                f"{m['iou']:.6f}",
                gt["x"], gt["y"], gt["w"], gt["h"],
                pred["x"], pred["y"], pred["w"], pred["h"],
                pred["score"],
                gt["line_number"],
                pred["line_number"],
                gt["raw"],
                pred["raw"]
            ])

        # FN rows: GT que no fue encontrado
        for gi in sorted(unmatched_gt):
            gt = gt_boxes[gi]

            writer.writerow([
                frame_id,
                image_name,
                tracker_name,
                "FN",
                gt["obj_id"],
                "",
                "",
                gt["x"], gt["y"], gt["w"], gt["h"],
                "", "", "", "",
                "",
                gt["line_number"],
                "",
                gt["raw"],
                ""
            ])

        # FP rows: predicción falsa
        for pi in sorted(unmatched_pred):
            pred = pred_boxes[pi]

            writer.writerow([
                frame_id,
                image_name,
                tracker_name,
                "FP",
                "",
                pred["obj_id"],
                "",
                "", "", "", "",
                pred["x"], pred["y"], pred["w"], pred["h"],
                pred["score"],
                "",
                pred["line_number"],
                "",
                pred["raw"]
            ])


# =========================
# LOAD DATA
# =========================

image_files = load_image_files(IMG_DIR)
frame_to_image = {i + 1: img_path for i, img_path in enumerate(image_files)}

print(f"Imágenes encontradas: {len(image_files)}")

gt_by_frame = parse_mot_file(GT_PATH, is_gt=True)
print(f"Frames con GT: {len(gt_by_frame)}")

pred_by_tracker = {}
available_trackers = []

for tracker_name in TRACKERS:
    pred_path = PRED_ROOT / tracker_name / f"{SEQ_NAME}.txt"

    if pred_path.exists():
        pred_by_tracker[tracker_name] = parse_mot_file(pred_path, is_gt=False)
        available_trackers.append(tracker_name)

        total_preds = sum(len(v) for v in pred_by_tracker[tracker_name].values())

        print(
            f"Tracker cargado: {tracker_name} | "
            f"predicciones: {total_preds} | "
            f"{pred_path}"
        )
    else:
        print(f"[WARNING] No existe predicción para tracker {tracker_name}: {pred_path}")

if not available_trackers:
    raise FileNotFoundError("No se encontró ningún archivo de predicciones válido.")

CURRENT_TRACKER_INDEX = min(CURRENT_TRACKER_INDEX, len(available_trackers) - 1)

left_pad, top_pad, right_pad, bottom_pad = compute_padding(
    frame_to_image,
    gt_by_frame,
    pred_by_tracker
)

print("Padding usado:")
print(f"  left={left_pad}, top={top_pad}, right={right_pad}, bottom={bottom_pad}")

init_log(LOG_PATH)
logged_frame_tracker = set()

print(f"\nLog creado en: {LOG_PATH}")

print("\nControles:")
print("  Cualquier tecla: siguiente frame")
print("  b: frame anterior")
print("  q o ESC: salir")
print("  s: guardar frame actual")
print("  t: cambiar tracker")
print("  l: mostrar/ocultar etiquetas")

print("\nInterpretación de colores:")
print("  VERDE   = cacao real encontrado correctamente")
print("  NARANJA = cacao real que el tracker no encontró")
print("  ROJO    = predicción falsa del tracker")

# =========================
# VISUALIZATION LOOP
# =========================

current_index = 0

while True:
    frame_id = current_index + 1

    if frame_id not in frame_to_image:
        print(f"[WARNING] Frame {frame_id} no tiene imagen asociada")
        break

    img_path = frame_to_image[frame_id]
    img_bgr = cv2.imread(str(img_path))

    if img_bgr is None:
        print(f"[WARNING] No se pudo leer imagen: {img_path}")
        current_index += 1

        if current_index >= len(image_files):
            break

        continue

    tracker_name = available_trackers[CURRENT_TRACKER_INDEX]

    img_h, img_w = img_bgr.shape[:2]

    canvas_h = img_h + top_pad + bottom_pad
    canvas_w = img_w + left_pad + right_pad

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = COLOR_BG

    x_offset = left_pad
    y_offset = top_pad

    canvas[y_offset:y_offset + img_h, x_offset:x_offset + img_w] = img_bgr

    # Borde del frame real
    cv2.rectangle(
        canvas,
        (x_offset, y_offset),
        (x_offset + img_w - 1, y_offset + img_h - 1),
        COLOR_FRAME,
        2
    )

    gt_boxes = gt_by_frame.get(frame_id, [])
    pred_boxes = pred_by_tracker[tracker_name].get(frame_id, [])

    matches, unmatched_gt, unmatched_pred = greedy_match(
        gt_boxes,
        pred_boxes,
        IOU_MATCH_THRESH
    )

    matched_gt = {m["gt_idx"] for m in matches}

    # =========================
    # DRAW GT
    # =========================
    # VERDE   = GT encontrado por el tracker
    # NARANJA = GT perdido por el tracker

    for gi, gt in enumerate(gt_boxes):
        if gi in matched_gt:
            color = COLOR_MATCH
            label = f"OK GT:{gt['obj_id']}"
            thickness = 2
        else:
            color = COLOR_FN
            label = f"MISS GT:{gt['obj_id']}"
            thickness = 2

        draw_box(
            canvas,
            gt,
            x_offset,
            y_offset,
            color,
            thickness,
            label
        )

    # =========================
    # DRAW ONLY FALSE POSITIVE PREDS
    # =========================
    # ROJO = predicción que no coincide con ningún GT.
    # Las predicciones correctas no se dibujan para evitar confusión.

    for pi in sorted(unmatched_pred):
        pred = pred_boxes[pi]

        color = COLOR_FP
        label = f"FP P:{pred['obj_id']} {pred['score']:.2f}"
        thickness = 2

        draw_box(
            canvas,
            pred,
            x_offset,
            y_offset,
            color,
            thickness,
            label
        )

    tp = len(matches)
    fp = len(unmatched_pred)
    fn = len(unmatched_gt)

    # =========================
    # LOG CURRENT FRAME
    # =========================

    log_key = (frame_id, tracker_name)

    if LOG_REVISITS or log_key not in logged_frame_tracker:
        append_frame_log(
            LOG_PATH,
            frame_id,
            img_path.name,
            tracker_name,
            gt_boxes,
            pred_boxes,
            matches,
            unmatched_gt,
            unmatched_pred
        )

        logged_frame_tracker.add(log_key)

        print(
            f"[LOG] frame {frame_id:06d} | tracker={tracker_name} | "
            f"GT={len(gt_boxes)} Pred={len(pred_boxes)} "
            f"Correct={tp} FalsePred={fp} Missed={fn}"
        )

    # =========================
    # TEXT INFO
    # =========================

    info = (
        f"{SEQ_NAME} | frame {frame_id}/{len(image_files)} | "
        f"tracker: {tracker_name} | image: {img_w}x{img_h}"
    )

    counts = (
        f"GT real: {len(gt_boxes)} | Tracker pred: {len(pred_boxes)} | "
        f"Correct: {tp} | False pred: {fp} | Missed: {fn} | IoU: {IOU_MATCH_THRESH}"
    )

    legend = (
        "GREEN=correct | ORANGE=missed GT | "
        "RED=false prediction | white border=image"
    )

    cv2.putText(
        canvas,
        info,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        COLOR_TEXT,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        counts,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        COLOR_TEXT,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        legend,
        (20, canvas_h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_TEXT,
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

    cv2.imshow("GT vs Predictions Viewer", display)

    key = cv2.waitKey(0) & 0xFF

    if key == ord("q") or key == 27:
        break

    elif key == ord("b"):
        current_index = max(0, current_index - 1)

    elif key == ord("s"):
        save_path = f"debug_gt_pred_{SEQ_NAME}_{tracker_name}_frame_{frame_id:06d}.jpg"
        cv2.imwrite(save_path, canvas)
        print(f"Guardado: {save_path}")

    elif key == ord("t"):
        CURRENT_TRACKER_INDEX = (CURRENT_TRACKER_INDEX + 1) % len(available_trackers)
        print(f"Tracker cambiado a: {available_trackers[CURRENT_TRACKER_INDEX]}")

    elif key == ord("l"):
        SHOW_LABELS = not SHOW_LABELS
        print(f"SHOW_LABELS = {SHOW_LABELS}")

    else:
        current_index += 1

        if current_index >= len(image_files):
            print("Fin de la secuencia.")
            break

cv2.destroyAllWindows()

print(f"\nLog final guardado en: {LOG_PATH}")