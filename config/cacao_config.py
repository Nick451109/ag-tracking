from .loftr_config import loftr_cfg

# =========================
# GENERAL CONFIGS
# =========================

# OJO:
# No poner /MOT/ aquí, porque run.py ya agrega 'MOT/'
datadir = 'data/CacaoMOT/'
outdir = 'output/CacaoMOT/'

train_set = [
    'seq011',
    'seq012',
    'seq013',
    'seq014',
    'seq015',
]

val_set = [
    
]

test_set = [
    'seq007',
]

# Para correr predict/eval sobre tu única secuencia
sets = test_set

# =========================
# TASK CONFIGS
# =========================

task = 'track'   # 'play' 'det' 'slam' 'track'
mode = 'predict' # 'train' 'eval' 'predict'

# El repo usa a veces "detector" y a veces el typo "dectector".
# Por eso dejamos ambas variables.
detector = 'oracle' #'yolov8' #'frcnn'
dectector = detector

tracker = 'oracle_iou' #'bytetrack' #'agt'
oracle_iou_thresh = 0.30
oracle_max_age = 2

device = 0

# =========================
# YOLO CONFIGS
# =========================

# CAMBIA ESTA RUTA por la ruta real de tu detector de cacao
#yolo_maker = "/home/cidis/Documents/cocoa_dataset_filtering/runs_cocoa_health/TU_RUN/weights/best.pt"
#yolo_maker = "./cacao_models/yolo11s_cocoa_split_master_excluded_stable_EXCLUDED/weights/best.pt"
yolo_maker = "./cacao_models/models_yolov8_juan/weights/best.pt"

# No es crítico para track si ya tienes el .pt,
# pero se deja por consistencia con la estructura original
yolo_data = "config/cacao_coco.yaml"

# YAML propio de ByteTrack para cacao
bytetrack_cfg = "config/cacao_bytetrack.yaml"

# =========================
# TRAINING CONFIGS
# =========================
# Se dejan para evitar errores si alguna función espera estas claves.
# Para ByteTrack predict/eval no son lo principal.

anchors = 200
num_workers = 8
epoch_start = 0
#checkpoint = "output/CacaoMOT/MOT/det/frcnn/train/26.07.02.09.34/ResNet50FPN_weights/model_epoch_50.pt"
checkpoint = "output/CacaoMOT/MOT/det/frcnn/train/26.07.20.09.40/ResNet50FPN_weights/model_epoch_50.pt"

epochs = 50
batch_size = 16
backbone = 'ResNet50FPN'
lr = 1e-3
momentum = 0.9
weight_decay = 1e-5
step_size = 3
gamma = 0.8

# =========================
# LOFTR CONFIGS
# =========================
# No se usa con ByteTrack, pero se conserva por compatibilidad.

loftr_window = 5
loftr_c_threshold = 0.2
loftr_border_rm = 2

loftr_cfg['fine_window_size'] = loftr_window
loftr_cfg['match_coarse']['thr'] = loftr_c_threshold
loftr_cfg['match_coarse']['border_rm'] = loftr_border_rm

# =========================
# EVALUATION METRICS
# =========================

track_metrics_eval = [
    "MOTA",
    "HOTA",
    "DetA",
    "AssA",
    "AssRe",
    "AssPr",
    "IDF1",
    "IDR",
    "IDP"
]

# =========================
# FINAL CFG DICTIONARY
# =========================

cfg = {
    'datadir': datadir,
    'outdir': outdir,
    'sets': sets,
    'train_set': train_set,
    'test_set': test_set,
    'val_set': val_set,

    'task': task,
    'mode': mode,

    # Se incluyen ambas claves por compatibilidad
    'detector': detector,
    'dectector': dectector,

    'tracker': tracker,
    'device': device,

    'oracle_iou_thresh': oracle_iou_thresh,
    'oracle_max_age': oracle_max_age,

    'yolo_maker': yolo_maker,
    'yolo_data': yolo_data,
    'bytetrack_cfg': bytetrack_cfg,

    'anchors': anchors,
    'num_workers': num_workers,
    'epoch_start': epoch_start,
    'checkpoint': checkpoint,
    'epochs': epochs,
    'batch_size': batch_size,
    'backbone': backbone,
    'lr': lr,
    'momentum': momentum,
    'weight_decay': weight_decay,
    'step_size': step_size,
    'gamma': gamma,

    'loftr_cfg': loftr_cfg,
    'track_metrics_eval': track_metrics_eval
}