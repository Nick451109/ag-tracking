import os
import argparse
import copy

from torch.utils.data import DataLoader

from lib.utils.render_utils import play
from lib.utils.track_eval import track_eval
from lib.models.tracker import byte_track, track, slam
from lib.models.oracle_iou_tracker import oracle_iou_track
from lib.trainers.frcnn_trainer import FrcnnTrainer
from lib.trainers.yolo_trainer import UltraTrainer
from lib.datasets.ag_mot import AgMOT, MergedAgMOT

from config.lettuce_config import cfg as cfg_lettuce
from config.apples_config import cfg as cfg_apples
from config.cacao_config import cfg as cfg_cacao


def add_mot_suffix(cfg):
    """
    Convierte:
        data/CacaoMOT/
        output/CacaoMOT/

    en:
        data/CacaoMOT/MOT/
        output/CacaoMOT/MOT/
    """

    for key in ["datadir", "outdir"]:
        path = cfg[key].rstrip("/")

        if not path.endswith("/MOT"):
            path = path + "/MOT"

        cfg[key] = path + "/"

    return cfg


def get_detector_name(cfg):
    """
    Some configs in this repo use 'dectector' instead of 'detector'.
    This keeps compatibility with both spellings.
    """
    if "detector" in cfg:
        return cfg["detector"]

    if "dectector" in cfg:
        return cfg["dectector"]

    raise KeyError("Config must contain either 'detector' or 'dectector'.")


if __name__ == "__main__":
    # =========================
    # PARSE DATASET ARGUMENT
    # =========================

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="AppleMOTS",
        help="Dataset to use: AppleMOTS, LettuceMOT, CacaoMOT"
    )
    args = parser.parse_args()

    dataset_name = args.dataset.lower()

    # =========================
    # SELECT CONFIGURATION
    # =========================

    if "lettuce" in dataset_name:
        cfg = copy.deepcopy(cfg_lettuce)
        benchmark = "LettuceMOT"
        cfg = add_mot_suffix(cfg)

    elif "apple" in dataset_name:
        cfg = copy.deepcopy(cfg_apples)
        benchmark = "AppleMOT"
        cfg = add_mot_suffix(cfg)

    elif "cacao" in dataset_name or "cocoa" in dataset_name:
        cfg = copy.deepcopy(cfg_cacao)
        benchmark = "CacaoMOT"
        cfg = add_mot_suffix(cfg)

    else:
        raise ValueError(
            f"Unknown dataset: {args.dataset}. "
            "Use AppleMOTS, LettuceMOT, CacaoMOT, or CocoaMOT."
        )

    print("Collection:", benchmark)

    # =========================
    # SET CONFIGURATIONS
    # =========================

    batch = 1 if cfg["task"] in ["play", "track", "slam"] else cfg["batch_size"]
    shuffle = False if cfg["task"] in ["play", "track", "slam"] else True
    train = cfg["task"] == "det" and cfg["mode"] == "train"

    print(
        "| task:", cfg["task"],
        "| mode:", cfg["mode"],
        "| datasets:", cfg["sets"],
        "|"
    )

    # Safeguard to avoid accidental execution and data overwrite
    inp = input("continue? (y/N): ")
    if inp.lower() != "y":
        exit()

    # =========================
    # LOAD DATASETS
    # =========================

    datasets = []
    dataloaders = []

    skip_dataset_loading = (
        cfg["task"] == "track"
        and cfg["mode"] == "predict"
        and cfg["tracker"] == "oracle_iou"
    )

    if skip_dataset_loading:
        print("Skipping dataset loading for oracle_iou tracker.")

    else:
        for i, seti in enumerate(cfg["sets"]):
            datasets.append(AgMOT(cfg, seti, train=train))
            dataloaders.append(
                DataLoader(
                    datasets[i],
                    batch_size=batch,
                    shuffle=shuffle,
                    num_workers=cfg["num_workers"]
                )
            )

    # =========================
    # PLAY MODE
    # =========================

    if cfg["task"] == "play":
        for dataloader, name in zip(dataloaders, cfg["sets"]):
            print("\n" * 2 + "dataset:", name)
            play(cfg, dataloader, name)

    # =========================
    # DETECTION MODE
    # =========================

    elif cfg["task"] == "det":
        detector_name = get_detector_name(cfg)

        # For YOLO training/eval/predict, switch from MOT structure to COCO structure
        if detector_name == "yolov8":
            cfg["datadir"] = cfg["datadir"].replace("/MOT/", "/COCO/")
            cfg["outdir"] = cfg["outdir"].replace("/MOT/", "/COCO/")

        merged = MergedAgMOT(datasets)

        if detector_name == "frcnn":
            trainer = FrcnnTrainer(cfg, merged)

        elif detector_name == "yolov8":
            trainer = UltraTrainer(cfg)

        else:
            raise ValueError(f"Invalid detector: {detector_name}")

        if cfg["mode"] == "train":
            trainer.train()

        elif cfg["mode"] == "eval":
            trainer.eval()

        elif cfg["mode"] == "predict":
            trainer.predict()

        else:
            raise ValueError(
                "Invalid mode: " + cfg["mode"] +
                " for task: det. Use train, eval or predict."
            )

    # =========================
    # SLAM MODE
    # =========================

    elif cfg["task"] == "slam":
        for dataloader, name in zip(dataloaders, cfg["sets"]):
            print("\n" * 2 + "dataset:", name)
            os.makedirs(cfg["outdir"] + "slam", exist_ok=True)
            slam(cfg, dataloader, name)

    # =========================
    # TRACKING MODE
    # =========================

    elif cfg["task"] == "track":
        if cfg["mode"] == "eval":
            track_eval(cfg, benchmark)

        elif cfg["mode"] == "predict":

            # ---------------------------------
            # ORACLE IOU TRACKER
            # ---------------------------------
            # Usa gt/gt.txt como detecciones perfectas,
            # pero ignora los IDs reales del GT.
            if cfg["tracker"] == "oracle_iou":
                os.makedirs(cfg["outdir"] + "trackers/" + cfg["tracker"], exist_ok=True)
                oracle_iou_track(cfg, cfg["sets"])

            # ---------------------------------
            # BYTETRACK
            # ---------------------------------
            elif cfg["tracker"] == "bytetrack":
                if "lettuce" in dataset_name:
                    raise ValueError("ByteTrack tracker is not yet available for LettuceMOT")

                # ByteTrack available for AppleMOT and CacaoMOT
                os.makedirs(cfg["outdir"] + "trackers/" + cfg["tracker"], exist_ok=True)
                byte_track(cfg, datasets)

            # ---------------------------------
            # TRACKTOR / AG / AGT
            # ---------------------------------
            else:
                for dataloader, name in zip(dataloaders, cfg["sets"]):
                    print("\n" * 2 + "dataset:", name)
                    os.makedirs(cfg["outdir"] + "trackers/" + cfg["tracker"], exist_ok=True)
                    track(cfg, dataloader, name)

        else:
            raise ValueError(
                "Invalid mode: " + cfg["mode"] +
                " for task: track. Use eval or predict. Training is not yet available."
            )

    else:
        raise ValueError(f"Invalid task: {cfg['task']}")