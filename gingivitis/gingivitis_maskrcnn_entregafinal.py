# Mask R-CNN para segmentación por instancias de gingivitis
# Exportado del notebook final de Kaggle. Los comentarios M0–M13
# o R0–R7 conservan el orden de sus bloques de ejecución.

import subprocess
import sys


# %% M0
subprocess.run(["nvidia-smi"], check=False)


# %% M1 · Instalar las dependencias
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.166", "albumentations==2.0.8"], check=True)


# %% M2 · Configurar el entrenamiento
import gc
import hashlib
import json
import math
import random
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
import ultralytics

from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.utils import draw_segmentation_masks
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Albumentations
from ultralytics.data.build import build_yolo_dataset
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, mask_iou
from ultralytics.utils.torch_utils import ModelEMA

ROOT = Path("/kaggle/working/Resultados_Finales_CriterioComun")
ENTRADAS = Path("/kaggle/input")

REANUDAR = "/kaggle/working/Resultados_Finales_CriterioComun/MaskRCNN_ResNet50_FPN/run_20261127_012608_644423"
LOTE_FISICO = 1
MAX_EPOCAS_POR_SESION = 10

P = dict(
    id="gingivitis_comun_v2",
    seed=42,
    imgsz=640,
    epochs=100,
    patience=20,
    validation_interval=1,
    min_delta=0.0,
    batch_efectivo=16,
    lr0=0.002,
    betas=[0.9, 0.999],
    weight_decay=0.0005,
    lrf=0.01,
    warmup_epochs=3,
    max_grad_norm=10.0,
    amp=True,
    close_mosaic=10,
    conf=0.001,
    nms=0.7,
    max_det=100,
    criterio="Mayor Mask mAP@0.5:0.95 en validación",
    desempate="Primera época",
)

AUMENTOS = dict(
    mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=0.0, translate=0.1, scale=0.5,
    shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5,
)

VERSIONES = dict(
    torch=str(torch.__version__),
    torchvision=str(torchvision.__version__),
    ultralytics=ultralytics.__version__,
    albumentations=A.__version__,
    numpy=np.__version__,
    opencv=cv2.__version__,
)

if VERSIONES["ultralytics"] != "8.4.166" or VERSIONES["albumentations"] != "2.0.8":
    raise RuntimeError("Reinicia la sesión y ejecuta M1 antes de importar.")

if not torch.cuda.is_available() or not torchvision.extension._has_ops():
    raise RuntimeError("Activa una GPU y comprueba las operaciones nativas de Torchvision.")

if MAX_EPOCAS_POR_SESION is not None and MAX_EPOCAS_POR_SESION < 1:
    raise ValueError("MAX_EPOCAS_POR_SESION debe ser positivo o None.")

DEVICE = torch.device("cuda:0")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(False)

def sembrar(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

print("GPU:", torch.cuda.get_device_name(0))
print("Versiones:", VERSIONES)


# %% M3 · Leer y verificar el dataset adjunto
from contextlib import ExitStack
from io import BytesIO
from zipfile import ZipFile

HASH_MANIFIESTO = "8485810bac649d7c37be7fbce4ca60d3bca6db068f85ba6441731f4a2157598b"
PARTICIONES = ("train", "valid", "test")
NOMBRE_MANIFIESTO = "manifiesto_dataset.csv"

def sha256(ruta):
    with Path(ruta).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

manifiestos = [
    p for p in ENTRADAS.rglob(NOMBRE_MANIFIESTO)
    if all(
        (p.parent / split / tipo).is_dir()
        for split in PARTICIONES
        for tipo in ("images", "labels")
    )
    and sha256(p) == HASH_MANIFIESTO
]

if len(manifiestos) > 1:
    raise RuntimeError("Adjunta solo una copia del dataset Gingivitis.")

LOCAL = Path(tempfile.mkdtemp(prefix="gingivitis_maskrcnn_"))
MANIFIESTO = LOCAL / NOMBRE_MANIFIESTO

with ExitStack() as recursos:
    if manifiestos:
        REF = manifiestos[0].parent
        contenido = manifiestos[0].read_bytes()

        def abrir_archivo(relativa):
            return (REF / relativa).open("rb")

    else:
        paquetes = list(ENTRADAS.rglob("gingivitis_mask_input*.zip"))
        if len(paquetes) != 1:
            raise FileNotFoundError(
                "No encontré el ZIP ni el dataset extraído con su manifiesto en Input."
            )

        REF = paquetes[0]
        paquete = recursos.enter_context(ZipFile(REF))
        contenido = paquete.read(NOMBRE_MANIFIESTO)

        def abrir_archivo(relativa):
            return paquete.open(relativa.as_posix())

    if hashlib.sha256(contenido).hexdigest() != HASH_MANIFIESTO:
        raise ValueError("El manifiesto de entrada difiere del verificado.")

    MANIFIESTO.write_bytes(contenido)
    manifest = pd.read_csv(BytesIO(contenido))

    for fila in manifest.itertuples(index=False):
        archivos = [
            ("images", fila.imagen, fila.sha256_imagen),
            ("labels", fila.etiqueta, fila.sha256_etiqueta),
        ]

        for tipo, nombre, firma in archivos:
            relativa = Path(fila.split) / tipo / nombre
            destino = LOCAL / relativa
            destino.parent.mkdir(parents=True, exist_ok=True)

            with abrir_archivo(relativa) as origen, destino.open("wb") as salida:
                shutil.copyfileobj(origen, salida)

            if sha256(destino) != firma:
                raise ValueError(f"Archivo distinto del manifiesto: {relativa}")

composicion = (
    manifest.groupby("split")
    .agg(imagenes=("imagen", "size"), instancias=("instancias", "sum"))
    .reindex(PARTICIONES)
)

print(composicion)


# %% M4 · Convertir los polígonos en máscaras
def config_datos(mosaic):
    cfg = get_cfg(overrides={
        **AUMENTOS,
        "mosaic": mosaic,
        "task": "segment",
        "imgsz": P["imgsz"],
        "mask_ratio": 1,
        "overlap_mask": False,
        "rect": False,
        "cache": False,
    })
    cfg.augmentations = [
        A.Blur(p=0.01),
        A.MedianBlur(p=0.01),
        A.ToGray(p=0.01),
    ]
    return cfg

def comprobar_aumentos(base):
    capa = next(
        (t for t in base.transforms.transforms if isinstance(t, Albumentations)),
        None,
    )
    if capa is None or capa.transform is None:
        raise RuntimeError("No se cargaron los aumentos de Albumentations.")

    tipos = [type(t).__name__ for t in capa.transform.transforms]
    if tipos != ["Blur", "MedianBlur", "ToGray"]:
        raise RuntimeError(f"Aumentos inesperados: {tipos}")

class DatosMask(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        muestra = self.base[i]
        img = muestra["img"].float() / 255.0
        _, h, w = img.shape

        xywh = muestra["bboxes"].float().reshape(-1, 4)
        centro, mitad = xywh[:, :2], xywh[:, 2:] / 2
        cajas = torch.cat((centro - mitad, centro + mitad), dim=1)
        cajas = cajas.clamp(0, 1) * cajas.new_tensor([w, h, w, h])

        if not torch.all(cajas[:, 2:] > cajas[:, :2]):
            raise ValueError(f"Cajas degeneradas: {self.base.im_files[i]}")

        return img, {
            "boxes": cajas,
            "labels": torch.ones(len(cajas), dtype=torch.int64),
            "masks": muestra["masks"].reshape(len(cajas), h, w).to(torch.uint8),
        }

def collate(batch):
    return tuple(zip(*batch))

sembrar(P["seed"])
datos = {}

for split in PARTICIONES:
    base = build_yolo_dataset(
        cfg=config_datos(AUMENTOS["mosaic"]),
        img_path=str(LOCAL / split / "images"),
        batch=P["batch_efectivo"],
        data={"names": {0: "gingivitis"}, "nc": 1, "channels": 3},
        mode="train" if split == "train" else "val",
        rect=False,
        stride=32,
    )

    esperado = manifest[manifest["split"] == split]

    if {Path(p).name for p in base.im_files} != set(esperado["imagen"]):
        raise RuntimeError(f"Las imágenes cargadas de {split} difieren del manifiesto.")

    if sum(len(x["cls"]) for x in base.labels) != int(esperado["instancias"].sum()):
        raise RuntimeError(f"Las instancias de {split} difieren del manifiesto.")

    datos[split] = DatosMask(base)

comprobar_aumentos(datos["train"].base)

def preparar_epoca(epoca):
    seed = P["seed"] + epoca
    sembrar(seed)
    base = datos["train"].base

    base.buffer.clear()
    for i in range(len(base.ims)):
        base.ims[i] = base.im_hw0[i] = base.im_hw[i] = None

    mosaic = AUMENTOS["mosaic"] if epoca <= P["epochs"] - P["close_mosaic"] else 0.0
    base.transforms = base.build_transforms(config_datos(mosaic))
    comprobar_aumentos(base)

    return torch.Generator().manual_seed(seed)

valid = DataLoader(datos["valid"], batch_size=1, collate_fn=collate, num_workers=0)
test = DataLoader(datos["test"], batch_size=1, collate_fn=collate, num_workers=0)

print("Particiones cargadas con las imágenes y polígonos verificados.")


# %% M5 · Crear Mask R-CNN y comprobar el lote físico
def crear_modelo():
    red = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
        weights_backbone=None,
        trainable_backbone_layers=5,
        min_size=P["imgsz"],
        max_size=P["imgsz"],
        box_score_thresh=P["conf"],
        box_nms_thresh=P["nms"],
        box_detections_per_img=P["max_det"],
    )

    entrada_box = red.roi_heads.box_predictor.cls_score.in_features
    entrada_mask = red.roi_heads.mask_predictor.conv5_mask.in_channels
    red.roi_heads.box_predictor = FastRCNNPredictor(entrada_box, 2)
    red.roi_heads.mask_predictor = MaskRCNNPredictor(entrada_mask, 256, 2)

    return red.to(DEVICE)

def crear_optimizador(red):
    decay, sin_decay = [], []

    for nombre, parametro in red.named_parameters():
        if parametro.requires_grad:
            grupo = sin_decay if parametro.ndim == 1 or nombre.endswith(".bias") else decay
            grupo.append(parametro)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": P["weight_decay"]},
            {"params": sin_decay, "weight_decay": 0.0},
        ],
        lr=P["lr0"],
        betas=tuple(P["betas"]),
    )

def enviar(imgs, targets):
    imagenes_gpu = [x.to(DEVICE) for x in imgs]
    objetivos_gpu = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
    return imagenes_gpu, objetivos_gpu

def autocast():
    return torch.autocast(
        device_type=DEVICE.type, dtype=torch.float16, enabled=P["amp"],
    )

class PruebaNoFinita(RuntimeError):
    pass


def probar_lote(n, usar_amp):
    preparar_epoca(1)
    red = crear_modelo()
    ema_prueba = ModelEMA(red)
    opt = crear_optimizador(red)
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)

    indices = sorted(
        range(len(datos["train"])),
        key=lambda i: -len(datos["train"].base.labels[i]["cls"]),
    )[:n]
    x, y = enviar(*collate([datos["train"][i] for i in indices]))
    red.train()

    warmup = round(
        P["warmup_epochs"]
        * math.ceil(len(datos["train"]) / P["batch_efectivo"])
    )

    pasos_ok = 0
    for intento in range(10):
        for grupo in opt.param_groups:
            grupo["lr"] = P["lr0"] * min(1.0, intento / max(1, warmup))

        opt.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16, enabled=usar_amp):
            perdidas = red(x, y)
            total = sum(perdidas.values())

        if not torch.isfinite(total):
            detalle = ", ".join(
                f"{k}={v.detach().item():.5g}" for k, v in perdidas.items()
            )
            raise PruebaNoFinita(f"Lote {n}, paso {intento + 1}: {detalle}")

        escalador.scale(total).backward()
        escalador.unscale_(opt)

        norma = torch.nn.utils.clip_grad_norm_(
            red.parameters(), P["max_grad_norm"]
        )
        if not usar_amp and not torch.isfinite(norma):
            raise PruebaNoFinita(
                f"Lote {n}, paso {intento + 1}: gradientes no finitos."
            )

        escala_anterior = escalador.get_scale()
        escalador.step(opt)
        escalador.update()

        if escalador.get_scale() >= escala_anterior:
            ema_prueba.update(red)
            pasos_ok += 1
            if pasos_ok == 2:
                torch.cuda.synchronize()
                return

    raise PruebaNoFinita(
        f"Lote {n}: no se completaron dos pasos con gradientes finitos."
    )


ORIGEN_REANUDACION = Path(REANUDAR.strip()) if REANUDAR.strip() else None
usar_amp = P["amp"]

if ORIGEN_REANUDACION:
    anterior = json.loads(
        (ORIGEN_REANUDACION / "configuracion.json").read_text()
    )
    usar_amp = anterior["protocolo"]["amp"]
    candidatos = [anterior["lote_fisico"]]
else:
    candidatos = [16, 8, 4, 2, 1] if LOTE_FISICO is None else [LOTE_FISICO]

FALLOS_MEMORIA = []
BATCH = None

for n in candidatos:
    if not isinstance(n, int) or n < 1 or P["batch_efectivo"] % n:
        raise ValueError("El lote físico debe ser un divisor positivo de 16.")

    while True:
        precision = "AMP FP16" if usar_amp else "FP32"
        print(f"Probando lote {n} con {precision}...", flush=True)

        try:
            probar_lote(n, usar_amp)
        except torch.cuda.OutOfMemoryError:
            FALLOS_MEMORIA.append(n)
            print(f"GPU sin memoria con lote {n} y {precision}.")
            break
        except PruebaNoFinita as error:
            if not usar_amp or ORIGEN_REANUDACION:
                raise
            print(error)
            print("Reintentando en FP32 con un modelo recién inicializado.")
            usar_amp = False
        else:
            BATCH = n
            break
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    if BATCH is not None:
        break

if BATCH is None:
    raise RuntimeError("La GPU no pudo ejecutar ninguno de los lotes probados.")

P["amp"] = usar_amp
ACUM = P["batch_efectivo"] // BATCH

sembrar(P["seed"])
model = crear_modelo()
ema = ModelEMA(model)
optimizer = crear_optimizador(model)
scaler = torch.amp.GradScaler("cuda", enabled=P["amp"])

print(
    f"Listo: {precision} | lote físico {BATCH} | acumulación {ACUM} | "
    f"efectivo objetivo {BATCH * ACUM}"
)


# %% M6 · Definir y comprobar la validación
def evaluar(loader):
    ema.ema.eval()
    emparejador = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    tp, scores, pred_cls, ref_cls = [], [], [], []

    with torch.inference_mode():
        for imgs, targets in loader:
            salidas = ema.ema([x.to(DEVICE) for x in imgs])

            for salida, gt in zip(salidas, targets):
                orden = salida["scores"].argsort(descending=True)
                pcls = (salida["labels"][orden] - 1).cpu()
                gcls = gt["labels"] - 1
                correctas = torch.zeros((len(pcls), 10), dtype=torch.bool)

                if len(pcls) and len(gcls):
                    g = gt["masks"].to(DEVICE).flatten(1).float()
                    p = (salida["masks"][orden, 0] > 0.5).flatten(1).float()
                    correctas = BaseValidator.match_predictions(
                        emparejador, pcls, gcls, mask_iou(g, p).cpu(),
                    )

                tp.append(correctas.numpy())
                scores.append(salida["scores"][orden].cpu().numpy())
                pred_cls.append(pcls.numpy())
                ref_cls.append(gcls.numpy())

    tp, scores, pred_cls, ref_cls = map(
        np.concatenate, (tp, scores, pred_cls, ref_cls),
    )

    if not len(ref_cls):
        raise ValueError("No hay instancias de referencia para calcular AP.")

    if len(scores):
        r = ap_per_class(
            tp=tp, conf=scores, pred_cls=pred_cls, target_cls=ref_cls,
            plot=False, names={0: "gingivitis"},
        )
        precision, recall, ap = r[2], r[3], r[5]
        valores = [ap[:, 0].mean(), ap.mean(), precision.mean(), recall.mean()]
    else:
        valores = [0.0] * 4

    claves = (
        "mask_mAP50", "mask_mAP50_95",
        "mask_precision_ultralytics", "mask_recall_ultralytics",
    )
    metricas = dict(zip(claves, map(float, valores)))

    if not all(math.isfinite(v) and 0 <= v <= 1 for v in metricas.values()):
        raise ValueError("Métricas de evaluación fuera de rango.")

    return metricas

@torch.no_grad()
def evaluar_perdida(loader):
    red = ema.ema
    red.train()

    for modulo in red.modules():
        if isinstance(modulo, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
            modulo.eval()

    total = mascara = cantidad = 0

    try:
        for imgs, targets in loader:
            x, y = enviar(imgs, targets)
            with autocast():
                losses = red(x, y)

            total += float(sum(losses.values())) * len(x)
            mascara += float(losses["loss_mask"]) * len(x)
            cantidad += len(x)
    finally:
        red.eval()

    if not math.isfinite(total) or not math.isfinite(mascara):
        raise ValueError("Pérdida de validación no finita.")

    return total / cantidad, mascara / cantidad

with torch.random.fork_rng(devices=[0]):
    torch.manual_seed(P["seed"])
    minival = [next(iter(valid))]
    print("Pérdida de diagnóstico:", evaluar_perdida(minival))
    print("Métricas de diagnóstico:", evaluar(minival))

del minival


# %% M7 · Definir el entrenamiento por época
WARMUP_PASOS = round(
    P["warmup_epochs"] * math.ceil(len(datos["train"]) / P["batch_efectivo"])
)

def entrenar_epoca(epoca, contadores):
    loader = DataLoader(
        datos["train"],
        batch_size=BATCH,
        shuffle=True,
        generator=preparar_epoca(epoca),
        collate_fn=collate,
        num_workers=0,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = mascara = cantidad = 0
    lr = 0.0

    for i, (imgs, targets) in enumerate(loader):
        inicio = (i // ACUM) * P["batch_efectivo"]
        tam_grupo = min(P["batch_efectivo"], len(loader.dataset) - inicio)

        if i % ACUM == 0:
            factor = (1 - (epoca - 1) / P["epochs"]) * (1 - P["lrf"]) + P["lrf"]
            warmup = min(1.0, contadores["pasos"] / max(1, WARMUP_PASOS))
            lr = P["lr0"] * factor * warmup

            for grupo in optimizer.param_groups:
                grupo["lr"] = lr

        x, y = enviar(imgs, targets)
        with autocast():
            losses = model(x, y)
            loss = sum(losses.values())

        if not torch.isfinite(loss):
            raise RuntimeError(f"Pérdida no finita en época {epoca}, lote {i + 1}.")

        scaler.scale(loss * len(x) / tam_grupo).backward()

        if (i + 1) % ACUM == 0 or i + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), P["max_grad_norm"])
            escala = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() < escala:
                contadores["saltos_amp"] += 1
            else:
                ema.update(model)

            contadores["pasos"] += 1
            optimizer.zero_grad(set_to_none=True)

        total += float(loss.detach()) * len(x)
        mascara += float(losses["loss_mask"].detach()) * len(x)
        cantidad += len(x)

    return total / cantidad, mascara / cantidad, lr


# %% M8 · Preparar la carpeta y los respaldos
CONFIG = dict(
    modelo="Mask R-CNN ResNet50-FPN",
    protocolo=P,
    aumentos=AUMENTOS,
    albumentations=[A.to_dict(t) for t in config_datos(1.0).augmentations],
    manifiesto_sha256=HASH_MANIFIESTO,
    versiones=VERSIONES,
    lote_fisico=BATCH,
    acumulacion=ACUM,
    warmup_pasos=WARMUP_PASOS,
    mask_ratio=1,
    overlap_mask=False,
    trainable_backbone_layers=5,
    pesos="COCO_V1",
    ema_decay=0.9999,
    ema_tau=2000,
    orden_train=[Path(p).name for p in datos["train"].base.im_files],
)

def guardar(ruta, escribir):
    tmp = ruta.with_name(ruta.name + ".tmp")
    try:
        escribir(tmp)
        tmp.replace(ruta)
    finally:
        tmp.unlink(missing_ok=True)

def guardar_json(ruta, datos_json):
    guardar(
        ruta,
        lambda p: p.write_text(
            json.dumps(datos_json, indent=2, ensure_ascii=False),
            encoding="utf-8",
        ),
    )

def guardar_estado(epoca, history, mejor, sin_mejora, contadores):
    estado = dict(
        epoch=epoca,
        config=CONFIG,
        modelo=model.state_dict(),
        ema=ema.ema.state_dict(),
        ema_updates=ema.updates,
        optimizer=optimizer.state_dict(),
        scaler=scaler.state_dict(),
        history=history,
        mejor=mejor,
        sin_mejora=sin_mejora,
        contadores=contadores,
    )
    ruta = RUN / "reanudacion" / f"estado_{epoca % 2}.pth"
    guardar(ruta, lambda p: torch.save(estado, p))
    guardar_json(ruta.with_suffix(".json"), {"epoch": epoca, "sha256": sha256(ruta)})

def leer_estado(carpeta):
    candidatos = []

    for meta in (carpeta / "reanudacion").glob("estado_*.json"):
        try:
            registro = json.loads(meta.read_text())
            candidatos.append((
                int(registro["epoch"]),
                meta.with_suffix(".pth"),
                registro["sha256"],
            ))
        except (OSError, ValueError, KeyError):
            continue

    for epoca, ruta, firma in sorted(candidatos, reverse=True):
        try:
            if sha256(ruta) != firma:
                raise ValueError("El archivo no coincide con su firma.")

            estado = torch.load(ruta, map_location="cpu", weights_only=True)

            if estado["epoch"] != epoca or len(estado["history"]) != epoca:
                raise ValueError("La época y el historial no coinciden.")

        except (OSError, ValueError, RuntimeError, KeyError) as error:
            print(f"Respaldo {ruta.name} descartado: {error}")
            continue

        if estado["config"] != CONFIG:
            raise RuntimeError("La configuración, el lote o las versiones difieren del respaldo.")

        return estado

    raise RuntimeError("No hay un respaldo válido en REANUDAR.")

RUN = ROOT / "MaskRCNN_ResNet50_FPN" / f"run_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
(RUN / "reanudacion").mkdir(parents=True, exist_ok=False)
(RUN / "weights").mkdir()
BEST_PATH = RUN / "weights" / "best_mask_map.pth"

guardar_json(RUN / "configuracion.json", CONFIG)
guardar_json(RUN / "equipo.json", dict(
    plataforma="Kaggle",
    gpu=torch.cuda.get_device_name(0),
    cuda=torch.version.cuda,
    roialign_nativo=True,
    lotes_sin_memoria=FALLOS_MEMORIA,
    referencia=str(REF),
    reanudacion=str(ORIGEN_REANUDACION or ""),
))
shutil.copyfile(MANIFIESTO, RUN / NOMBRE_MANIFIESTO)
composicion.to_csv(RUN / "composicion_dataset.csv")

print("Carpeta de salida:", RUN)


# %% M9 · Entrenar y guardar el avance
if any((RUN / "reanudacion").iterdir()):
    raise RuntimeError("Para continuar este entrenamiento, inicia una sesión con REANUDAR.")

history, mejor, sin_mejora = [], None, 0
contadores = {"pasos": 0, "saltos_amp": 0}

if ORIGEN_REANUDACION:
    estado = leer_estado(ORIGEN_REANUDACION)

    model.load_state_dict(estado["modelo"])
    ema.ema.load_state_dict(estado["ema"])
    ema.updates = estado["ema_updates"]
    optimizer.load_state_dict(estado["optimizer"])
    scaler.load_state_dict(estado["scaler"])

    history = estado["history"]
    mejor = estado["mejor"]
    sin_mejora = estado["sin_mejora"]
    contadores = estado["contadores"]
    del estado

def exportar_progreso(mejora):
    guardar(RUN / "results.csv", lambda p: pd.DataFrame(history).to_csv(p, index=False))
    if mejora:
        guardar(BEST_PATH, lambda p: torch.save(mejor, p))

guardar_estado(len(history), history, mejor, sin_mejora, contadores)
prueba = leer_estado(RUN)
del prueba

if history:
    exportar_progreso(mejora=True)

print(f"Respaldo comprobado. Épocas recuperadas: {len(history)}.", flush=True)

ultima_epoca = P["epochs"]
if MAX_EPOCAS_POR_SESION is not None:
    ultima_epoca = min(ultima_epoca, len(history) + MAX_EPOCAS_POR_SESION)

for epoca in range(len(history) + 1, ultima_epoca + 1):
    if sin_mejora >= P["patience"]:
        break

    inicio = perf_counter()
    train_total, train_mask, lr = entrenar_epoca(epoca, contadores)

    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(P["seed"])
        val_total, val_mask = evaluar_perdida(valid)
        met = evaluar(valid)

    score = met["mask_mAP50_95"]

    history.append(dict(
        epoch=epoca,
        train_loss=train_total,
        val_loss=val_total,
        train_mask_loss=train_mask,
        val_mask_loss=val_mask,
        lr=lr,
        **{f"val_{k}": v for k, v in met.items()},
        **contadores,
    ))

    mejora = mejor is None or score > mejor["val_mask_mAP50_95"]

    if mejora:
        mejor = dict(
            epoch=epoca,
            val_mask_mAP50_95=score,
            model_state_dict={
                k: v.detach().to("cpu", copy=True)
                for k, v in ema.ema.state_dict().items()
            },
        )
        sin_mejora = 0
    else:
        sin_mejora += 1

    guardar_estado(epoca, history, mejor, sin_mejora, contadores)
    exportar_progreso(mejora)

    print(
        f"Época {epoca}/{P['epochs']} | máscara train={train_mask:.4f}, val={val_mask:.4f} | "
        f"mAP val={score:.4f} | mejor={mejor['epoch']} | paciencia={sin_mejora}/{P['patience']} | "
        f"{(perf_counter() - inicio) / 60:.1f} min",
        flush=True,
    )

TERMINADO = len(history) >= P["epochs"] or sin_mejora >= P["patience"]

if TERMINADO:
    guardar_json(RUN / "finalizacion.json", dict(
        epocas_ejecutadas=len(history),
        mejor_epoca=mejor["epoch"],
        mask_mAP50_95_val=mejor["val_mask_mAP50_95"],
        criterio=P["criterio"],
        motivo="paciencia" if sin_mejora >= P["patience"] else "maximo_epocas",
    ))
    print("Entrenamiento completo:", RUN)
else:
    print(f"Tramo guardado hasta la época {len(history)}. Siguiente época: {len(history) + 1}.")
    print("Carpeta del respaldo:", RUN)


# %% M10 · Exportar las métricas finales
if TERMINADO:
    checkpoint = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
    ema.ema.load_state_dict(checkpoint["model_state_dict"])
    epoch_best = checkpoint["epoch"]
    del checkpoint

    resultados = pd.DataFrame([
        dict(
            split=split,
            modelo=CONFIG["modelo"],
            mejor_epoca=epoch_best,
            epocas_ejecutadas=len(history),
            **evaluar(loader),
        )
        for split, loader in [("valid", valid), ("test", test)]
    ])
    resultados.to_csv(RUN / "metricas_finales.csv", index=False)

    historial = pd.read_csv(RUN / "results.csv")
    curvas = historial[["epoch", "train_mask_loss", "val_mask_loss"]].rename(
        columns={"train_mask_loss": "train_loss", "val_mask_loss": "val_loss"},
    )
    curvas.assign(modelo=CONFIG["modelo"], componente="mascaras").to_csv(
        RUN / "curvas_perdida.csv", index=False,
    )

    print(resultados.to_string(index=False))
else:
    print("Evaluación final pendiente. Puedes consultar el avance en results.csv.")


# %% M11 · Graficar pérdidas y Mask mAP
CSV_YOLO = ""
CSV_RTMDET = ""

if TERMINADO:
    fuentes = {
        "YOLOv8s-seg": CSV_YOLO,
        "Mask R-CNN": RUN / "curvas_perdida.csv",
        "RTMDet-Ins-S": CSV_RTMDET,
    }
    tablas = {nombre: pd.read_csv(ruta) for nombre, ruta in fuentes.items() if ruta}
    maximos = []

    for nombre, tabla in tablas.items():
        if not {"epoch", "train_loss"}.issubset(tabla.columns):
            raise ValueError(f"El CSV de {nombre} requiere epoch y train_loss.")

        for columna in ("train_loss", "val_loss"):
            if columna in tabla:
                tabla[columna] = pd.to_numeric(tabla[columna], errors="raise")
                serie = tabla[columna].dropna()

                if (
                    (columna == "train_loss" and serie.empty)
                    or not np.isfinite(serie).all()
                    or (serie < 0).any()
                ):
                    raise ValueError(f"Pérdidas inválidas en {nombre}, {columna}.")

                if not serie.empty:
                    maximos.append(serie.max())

    ymax = max(0.1, math.ceil(10 * max(maximos) * 1.05) / 10)

    fig, ejes = plt.subplots(
        1, len(tablas), sharey=True, squeeze=False, figsize=(5 * len(tablas), 4),
    )

    for ax, (nombre, tabla) in zip(ejes[0], tablas.items()):
        ax.plot(tabla["epoch"], tabla["train_loss"], color="#236477", label="Entrenamiento")

        if "val_loss" in tabla and tabla["val_loss"].notna().any():
            ax.plot(tabla["epoch"], tabla["val_loss"], "--", color="#A65E3B", label="Validación")

        ax.set(title=nombre, xlabel="Época", ylim=(0, ymax))
        ax.tick_params(axis="y", labelleft=True)
        ax.grid(alpha=0.25)
        ax.legend()

    ejes[0, 0].set_ylabel("Pérdida de máscara o segmentación")
    fig.tight_layout()
    fig.savefig(RUN / "perdidas_escala_comun.png", dpi=300, bbox_inches="tight")
    guardar_json(RUN / "fuentes_curvas.json", dict(
        ylim=[0, ymax],
        fuentes={k: str(v) for k, v in fuentes.items() if v},
    ))
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(historial["epoch"], historial["val_mask_mAP50_95"])
    ax.axvline(
        epoch_best, color="#A65E3B", linestyle="--",
        label=f"Época seleccionada: {epoch_best}",
    )
    ax.set(xlabel="Época", ylabel="Mask mAP@0.5:0.95 en validación", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUN / "mask_map_validacion.png", dpi=300)
    plt.show()

else:
    print("Figuras finales pendientes.")


# %% M12 · Guardar ejemplos de predicción
if TERMINADO:
    destino = RUN / "predicciones_test"
    destino.mkdir(exist_ok=True)

    nombres = {Path(p).name: i for i, p in enumerate(datos["test"].base.im_files)}
    seleccion = random.Random(P["seed"]).sample(sorted(nombres), min(6, len(nombres)))

    guardar_json(destino / "muestra.json", dict(
        semilla=P["seed"], archivos=seleccion, umbral_visual=0.25,
    ))

    ema.ema.eval()

    with torch.inference_mode():
        for j, nombre in enumerate(seleccion, start=1):
            imagen, gt = datos["test"][nombres[nombre]]
            salida = ema.ema([imagen.to(DEVICE)])[0]

            base = (imagen * 255).round().to(torch.uint8)
            pred = salida["masks"][salida["scores"] >= 0.25, 0].cpu() > 0.5

            vistas = [
                draw_segmentation_masks(base, masks, alpha=0.4, colors=color)
                if len(masks) else base
                for masks, color in [(gt["masks"].bool(), "green"), (pred, "red")]
            ]

            fig, ejes = plt.subplots(1, 2, figsize=(8, 4))

            for ax, vista, titulo in zip(ejes, vistas, ("Referencia", "Predicción")):
                ax.imshow(vista.permute(1, 2, 0).numpy())
                ax.set_title(titulo)
                ax.axis("off")

            fig.savefig(destino / f"muestra_{j:02}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

    print("Predicciones y resultados:", RUN)
else:
    print("Predicciones de prueba pendientes.")


# %% M13 · Exportar el respaldo
from pathlib import Path
from shutil import make_archive

run = Path("/kaggle/working/Resultados_Finales_CriterioComun/MaskRCNN_ResNet50_FPN/run_20261127_014551_265222")
zip_path = make_archive(
    "/kaggle/working/MaskRCNN_final",
    "zip",
    root_dir=run.parent,
    base_dir=run.name,
)
print(zip_path)
