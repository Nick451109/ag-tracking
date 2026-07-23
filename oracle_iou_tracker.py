from pathlib import Path
from collections import defaultdict


def read_gt_as_detections(gt_path):
    """
    Lee gt.txt en formato MOT:
    frame,id,x,y,w,h,conf,class,visibility

    Importante:
    - Ignora el ID real del ground truth.
    - Usa solamente las cajas como detecciones perfectas.
    """

    detections_by_frame = defaultdict(list)

    with open(gt_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) < 6:
                print(f"[WARNING] Línea inválida en {gt_path}:{line_number}")
                print(line)
                continue

            try:
                frame = int(float(parts[0]))

                # Este ID se lee solo como referencia, pero NO se usa.
                gt_id = int(float(parts[1]))

                x = float(parts[2])
                y = float(parts[3])
                w = float(parts[4])
                h = float(parts[5])

                if w <= 0 or h <= 0:
                    continue

                detections_by_frame[frame].append({
                    "frame": frame,
                    "gt_id": gt_id,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "line_number": line_number,
                })

            except Exception as e:
                print(f"[WARNING] Error leyendo {gt_path}:{line_number}: {e}")
                print(line)

    return detections_by_frame


def xywh_to_xyxy(box):
    x1 = box["x"]
    y1 = box["y"]
    x2 = box["x"] + box["w"]
    y2 = box["y"] + box["h"]

    return x1, y1, x2, y2


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(box_b)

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


def run_iou_association(detections_by_frame, match_iou_thresh=0.30, max_age=2):
    """
    Tracker oracle simple.

    Entrada:
    - cajas del GT como detecciones perfectas
    - sin usar IDs reales

    Salida:
    - IDs nuevos asignados por IoU temporal
    """

    next_track_id = 1
    active_tracks = {}

    output_rows = []

    frames = sorted(detections_by_frame.keys())

    for frame in frames:
        detections = detections_by_frame[frame]

        # Eliminar tracks viejos
        active_tracks = {
            track_id: track
            for track_id, track in active_tracks.items()
            if frame - track["last_frame"] <= max_age
        }

        candidates = []

        for track_id, track in active_tracks.items():
            previous_box = track["box"]

            for det_idx, det in enumerate(detections):
                iou = box_iou(previous_box, det)

                if iou >= match_iou_thresh:
                    candidates.append((iou, track_id, det_idx))

        # Matching greedy por IoU descendente
        candidates.sort(reverse=True, key=lambda item: item[0])

        matched_tracks = set()
        matched_detections = set()
        detection_to_track = {}

        for iou, track_id, det_idx in candidates:
            if track_id in matched_tracks:
                continue

            if det_idx in matched_detections:
                continue

            matched_tracks.add(track_id)
            matched_detections.add(det_idx)
            detection_to_track[det_idx] = track_id

        # Las detecciones no emparejadas crean nuevo track
        for det_idx, det in enumerate(detections):
            if det_idx not in detection_to_track:
                detection_to_track[det_idx] = next_track_id
                next_track_id += 1

        # Actualizar tracks y generar salida MOT
        for det_idx, det in enumerate(detections):
            track_id = detection_to_track[det_idx]

            active_tracks[track_id] = {
                "box": det,
                "last_frame": frame,
            }

            row = [
                frame,
                track_id,
                det["x"],
                det["y"],
                det["w"],
                det["h"],
                1.0,
                1,
                -1,
                -1,
            ]

            output_rows.append(row)

    return output_rows


def write_mot_results(out_path, rows):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            frame, track_id, x, y, w, h, score, cls, a, b = row

            line = (
                f"{int(frame)},"
                f"{int(track_id)},"
                f"{x:.2f},"
                f"{y:.2f},"
                f"{w:.2f},"
                f"{h:.2f},"
                f"{score:.6f},"
                f"{int(cls)},"
                f"{int(a)},"
                f"{int(b)}"
            )

            f.write(line + "\n")


def oracle_iou_track(cfg, sequence_names):
    """
    Ejecuta oracle_iou sobre una lista de secuencias.

    Lee:
      data/CacaoMOT/MOT/seqXXX/gt/gt.txt

    Escribe:
      output/CacaoMOT/MOT/trackers/oracle_iou/seqXXX.txt
    """

    datadir = Path(cfg["datadir"])
    outdir = Path(cfg["outdir"])

    tracker_name = cfg.get("tracker", "oracle_iou")

    match_iou_thresh = cfg.get("oracle_iou_thresh", 0.30)
    max_age = cfg.get("oracle_max_age", 2)

    output_tracker_dir = outdir / "trackers" / tracker_name
    output_tracker_dir.mkdir(parents=True, exist_ok=True)

    print("Oracle IoU tracker")
    print("datadir:", datadir)
    print("outdir:", outdir)
    print("tracker:", tracker_name)
    print("oracle_iou_thresh:", match_iou_thresh)
    print("oracle_max_age:", max_age)

    for seq_name in sequence_names:
        gt_path = datadir / seq_name / "gt" / "gt.txt"
        out_path = output_tracker_dir / f"{seq_name}.txt"

        if not gt_path.exists():
            print(f"[ERROR] No existe GT: {gt_path}")
            continue

        detections_by_frame = read_gt_as_detections(gt_path)

        if not detections_by_frame:
            print(f"[ERROR] No se encontraron detecciones oracle en: {gt_path}")
            continue

        rows = run_iou_association(
            detections_by_frame,
            match_iou_thresh=match_iou_thresh,
            max_age=max_age
        )

        write_mot_results(out_path, rows)

        num_frames = len(detections_by_frame)
        num_boxes = sum(len(v) for v in detections_by_frame.values())
        num_tracks = len(set(row[1] for row in rows))

        print("--------------------------------------")
        print(f"Secuencia: {seq_name}")
        print(f"Frames con GT: {num_frames}")
        print(f"Cajas usadas como detecciones: {num_boxes}")
        print(f"Tracks generados: {num_tracks}")
        print(f"Resultado guardado en: {out_path}")