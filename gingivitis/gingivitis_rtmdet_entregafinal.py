# RTMDet-Ins-S para segmentación por instancias de gingivitis
# Exportado del notebook final de Kaggle. Los comentarios M0–M13
# o R0–R7 conservan el orden de sus bloques de ejecución.


# %% R0 · Inspeccionar archivos adjuntos
from pathlib import Path
from zipfile import ZipFile

entrada = Path("/kaggle/input")
nombres_clave = {"data.yaml", "manifiesto_dataset.csv", "_annotations.coco.json"}

print("Archivos extraídos")
for archivo in sorted(entrada.rglob("*")):
    if archivo.is_file() and archivo.name in nombres_clave:
        print(archivo)

print("\nArchivos ZIP")
for archivo in sorted(entrada.rglob("*.zip")):
    with ZipFile(archivo) as zip_dataset:
        nombres = [Path(nombre) for nombre in zip_dataset.namelist()]
        print(f"\n{archivo}")
        for nombre in nombres:
            if nombre.name in nombres_clave:
                print(" ", nombre)
        print("  Etiquetas YOLO:", sum(
            nombre.suffix == ".txt" and "labels" in nombre.parts
            for nombre in nombres
        ))


# %% R1 · Verificar imágenes y etiquetas
from collections import Counter
from csv import DictReader
from hashlib import sha256
from pathlib import Path

entrada = Path("/kaggle/input")
manifiesto = entrada / "datasets/seminario2/gingivitis/manifiesto_dataset.csv"

with manifiesto.open(encoding="utf-8-sig", newline="") as archivo:
    filas = list(DictReader(archivo))

nombres = {fila[campo] for fila in filas for campo in ("imagen", "etiqueta")}
archivos_verificados = {}

for ruta in entrada.rglob("*"):
    if ruta.name in nombres and ruta.is_file():
        huella = sha256(ruta.read_bytes()).hexdigest()
        archivos_verificados[(ruta.name, huella)] = ruta

totales = Counter(fila["split"] for fila in filas)
pares_verificados = Counter()
faltantes = []

for fila in filas:
    imagen = (fila["imagen"], fila["sha256_imagen"])
    etiqueta = (fila["etiqueta"], fila["sha256_etiqueta"])

    if imagen in archivos_verificados and etiqueta in archivos_verificados:
        pares_verificados[fila["split"]] += 1
    else:
        faltantes.extend(
            (fila["split"], nombre)
            for nombre, huella in (imagen, etiqueta)
            if (nombre, huella) not in archivos_verificados
        )

for split in ("train", "valid", "test"):
    print(f"{split}: {pares_verificados[split]}/{totales[split]} pares verificados")

if faltantes:
    print("Primeros archivos ausentes o distintos del manifiesto:", faltantes[:5])


# %% R2 · Preparar y verificar el entorno
import subprocess
import sys
from pathlib import Path

def ejecutar(*argumentos):
    subprocess.run([str(arg) for arg in argumentos], check=True)

ejecutar(sys.executable, "-m", "pip", "install", "-q", "uv")
uv = [sys.executable, "-m", "uv"]

base_rtmdet = Path("/tmp/rtmdet_gingivitis")
base_rtmdet.mkdir(parents=True, exist_ok=True)
entorno_rtmdet = base_rtmdet / "entorno"
python_rtmdet = entorno_rtmdet / "bin/python"
repo_rtmdet = base_rtmdet / "mmdetection"

if not python_rtmdet.is_file():
    ejecutar(*uv, "python", "install", "3.11")
    ejecutar(*uv, "venv", "--python", "3.11", entorno_rtmdet)

instalar = [*uv, "pip", "install", "--python", str(python_rtmdet)]

ejecutar(
    *instalar, "torch==2.1.0", "torchvision==0.16.0",
    "--index-url", "https://download.pytorch.org/whl/cu121",
)
ejecutar(
    *instalar,
    "numpy==1.26.4", "opencv-python==4.11.0.86",
    "setuptools==69.5.1", "pycocotools==2.0.11",
    "mmengine==0.10.7", "mmcv==2.1.0", "mmdet==3.3.0",
    "--only-binary", "mmcv",
    "--find-links", "https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html",
)

if not repo_rtmdet.exists():
    ejecutar(
        "git", "clone", "--depth", "1", "--branch", "v3.3.0",
        "https://github.com/open-mmlab/mmdetection.git", repo_rtmdet,
    )

ejecutar(python_rtmdet, "-c", """
import torch
import mmcv
import mmdet
from mmcv.ops import nms

if not torch.cuda.is_available():
    raise RuntimeError("Activa la GPU en Kaggle.")

cajas = torch.tensor([[0., 0., 10., 10.]], device="cuda")
puntajes = torch.tensor([0.9], device="cuda")
nms(cajas, puntajes, 0.5)

print("GPU:", torch.cuda.get_device_name(0))
print("Entorno verificado:", torch.__version__, mmcv.__version__, mmdet.__version__)
""")


# %% R3 · Convertir las etiquetas verificadas a COCO
import json
import subprocess

pares = [
    (
        fila["split"],
        str(archivos_verificados[(fila["imagen"], fila["sha256_imagen"])]),
        str(archivos_verificados[(fila["etiqueta"], fila["sha256_etiqueta"])]),
        int(fila["instancias"]),
    )
    for fila in filas
]

coco_rtmdet = Path("/kaggle/working/RTMDet_Ins_S/coco")

codigo_coco = r"""
import json
import sys
from pathlib import Path

from PIL import Image
from pycocotools import mask

pares = json.load(sys.stdin)
destino = Path(sys.argv[1])
destino.mkdir(parents=True, exist_ok=True)

for split in ("train", "valid", "test"):
    imagenes = []
    anotaciones = []

    for particion, imagen, etiqueta, esperadas in pares:
        if particion != split:
            continue

        with Image.open(imagen) as foto:
            ancho, alto = foto.size

        imagen_id = len(imagenes) + 1
        imagenes.append({
            "id": imagen_id, "file_name": imagen,
            "width": ancho, "height": alto,
        })

        lineas = [
            linea.split() for linea in Path(etiqueta).read_text().splitlines()
            if linea.strip()
        ]
        if len(lineas) != esperadas:
            raise ValueError(f"{etiqueta}: {len(lineas)} instancias, se esperaban {esperadas}")

        for numero, campos in enumerate(lineas, start=1):
            if campos[0] != "0" or len(campos) < 7 or len(campos) % 2 == 0:
                raise ValueError(f"Polígono inválido en {etiqueta}, línea {numero}")

            poligono = [
                float(valor) * (ancho if i % 2 == 0 else alto)
                for i, valor in enumerate(campos[1:])
            ]
            rle = mask.frPyObjects([poligono], alto, ancho)[0]
            area = int(mask.area(rle))
            if area == 0:
                raise ValueError(f"Máscara vacía en {etiqueta}, línea {numero}")

            anotaciones.append({
                "id": len(anotaciones) + 1,
                "image_id": imagen_id,
                "category_id": 1,
                "segmentation": [poligono],
                "bbox": mask.toBbox(rle).tolist(),
                "area": area,
                "iscrowd": 0,
            })

    datos = {
        "info": {},
        "images": imagenes,
        "annotations": anotaciones,
        "categories": [{"id": 1, "name": "gingivitis"}],
    }
    (destino / f"{split}.json").write_text(json.dumps(datos), encoding="utf-8")
    print(f"{split}: {len(imagenes)} imágenes, {len(anotaciones)} instancias")
"""

subprocess.run(
    [str(python_rtmdet), "-c", codigo_coco, str(coco_rtmdet)],
    input=json.dumps(pares),
    text=True,
    check=True,
)


# %% R4 · Preparar el evaluador de máscaras
ejecutar(
    *instalar, "ultralytics==8.4.166",
    "torch==2.1.0", "torchvision==0.16.0",
    "numpy==1.26.4", "opencv-python==4.11.0.86",
)

salidas_rtmdet = Path("/kaggle/working/RTMDet_Ins_S")
salidas_rtmdet.mkdir(parents=True, exist_ok=True)

(salidas_rtmdet / "metricas_gingivitis.py").write_text(r'''
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from mmdet.registry import METRICS
from ultralytics.data.utils import polygons2masks_overlap
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, mask_iou


@METRICS.register_module()
class MetricasGingivitis(BaseMetric):
    default_prefix = "mascaras"

    def __init__(self, ann_file):
        super().__init__(collect_device="cpu")
        coco = json.loads(Path(ann_file).read_text(encoding="utf-8"))
        self.poligonos = defaultdict(list)
        for ann in coco["annotations"]:
            segmento = np.asarray(ann["segmentation"][0], dtype=np.float32)
            self.poligonos[ann["image_id"]].append(segmento.reshape(-1, 2))

        self.emparejador = SimpleNamespace(iouv=torch.linspace(0.50, 0.95, 10))

    def process(self, data_batch, data_samples):
        for muestra in data_samples:
            pred = muestra["pred_instances"]
            orden = pred["scores"].argsort(descending=True)
            scores = pred["scores"][orden]
            clases = pred["labels"][orden]
            segmentos = self.poligonos[int(muestra["img_id"])]
            clases_gt = torch.zeros(len(segmentos), dtype=torch.long)
            correctas = torch.zeros((len(scores), 10), dtype=torch.bool)

            if len(scores) and segmentos:
                alto, ancho = muestra["ori_shape"][:2]
                mascaras = pred["masks"][orden].bool()
                if mascaras.shape[-2:] != (alto, ancho):
                    raise ValueError("Las máscaras de RTMDet deben estar en la resolución original.")

                mapa, _ = polygons2masks_overlap((alto, ancho), segmentos)
                ids = np.arange(1, len(segmentos) + 1)[:, None, None]
                referencia = torch.from_numpy(mapa[None] == ids).to(mascaras.device)
                iou = mask_iou(referencia.flatten(1).float(), mascaras.flatten(1).float())
                correctas = BaseValidator.match_predictions(
                    self.emparejador, clases.cpu(), clases_gt, iou.cpu(),
                )

            self.results.append((
                correctas.numpy(), scores.cpu().numpy(),
                clases.cpu().numpy(), clases_gt.numpy(),
            ))

    def compute_metrics(self, results):
        tp, conf, pred_cls, target_cls = [np.concatenate(col) for col in zip(*results)]
        if not len(target_cls):
            raise ValueError("La partición evaluada no tiene anotaciones.")

        valores = dict(
            mask_mAP50=0.0, mask_mAP50_95=0.0,
            mask_precision_ultralytics=0.0, mask_recall_ultralytics=0.0,
        )
        if len(conf):
            salida = ap_per_class(
                tp=tp, conf=conf, pred_cls=pred_cls, target_cls=target_cls,
                names={0: "gingivitis"}, plot=False,
            )
            valores.update(
                mask_mAP50=float(salida[5][:, 0].mean()),
                mask_mAP50_95=float(salida[5].mean()),
                mask_precision_ultralytics=float(salida[2].mean()),
                mask_recall_ultralytics=float(salida[3].mean()),
            )
        return valores
''', encoding="utf-8")

ejecutar(
    python_rtmdet, "-c",
    f"import sys; sys.path.insert(0, {str(salidas_rtmdet)!r}); "
    "import metricas_gingivitis; print('Evaluador disponible')",
)


# %% R5 · Configurar RTMDet-Ins-S y probarlo
script_rtmdet = salidas_rtmdet / "ejecutar_rtmdet.py"
script_rtmdet.write_text(r'''
import sys
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules


repo, coco, salidas = map(Path, sys.argv[1:4])
modo = sys.argv[4]
register_all_modules()

cfg = Config.fromfile(
    repo / "configs/rtmdet/rtmdet-ins_s_8xb32-300e_coco.py"
)
cfg.custom_imports = dict(imports=["metricas_gingivitis"], allow_failed_imports=False)
import metricas_gingivitis

cfg.model.bbox_head.num_classes = 1
cfg.model.test_cfg.update(
    score_thr=0.001,
    nms=dict(type="nms", iou_threshold=0.7),
    max_per_img=100,
    mask_thr_binary=0.5,
)

for split, cargador, pipeline in (
    ("train", cfg.train_dataloader, cfg.train_pipeline),
    ("valid", cfg.val_dataloader, cfg.test_pipeline),
    ("test", cfg.test_dataloader, cfg.test_pipeline),
):
    entrenamiento = split == "train"
    cargador.update(
        batch_size=4 if entrenamiento else 1,
        num_workers=2,
        persistent_workers=False,
        drop_last=False,
        dataset=dict(
            type="CocoDataset",
            ann_file=str(coco / f"{split}.json"),
            data_prefix=dict(img=""),
            metainfo=dict(classes=("gingivitis",)),
            filter_cfg=dict(filter_empty_gt=False, min_size=0),
            test_mode=not entrenamiento,
            pipeline=pipeline,
        ),
    )

cfg.val_evaluator = dict(type="MetricasGingivitis", ann_file=str(coco / "valid.json"))
cfg.test_evaluator = dict(type="MetricasGingivitis", ann_file=str(coco / "test.json"))
cfg.randomness = dict(seed=42, deterministic=True)
cfg.auto_scale_lr = dict(enable=False, base_batch_size=16)
cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=100, val_interval=1)
cfg.optim_wrapper = dict(
    type="AmpOptimWrapper",
    loss_scale="dynamic",
    accumulative_counts=4,
    optimizer=dict(type="AdamW", lr=0.002, betas=(0.9, 0.999), weight_decay=0.0005),
    paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True),
)
cfg.param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, end_factor=1.0,
         begin=0, end=3, by_epoch=True, convert_to_iter_based=True),
    dict(type="LinearLR", start_factor=1.0, end_factor=0.01,
         begin=3, end=100, by_epoch=True),
]

criterio = "mascaras/mask_mAP50_95"
cfg.default_hooks.checkpoint = dict(
    type="CheckpointHook", interval=1, max_keep_ckpts=2,
    save_best=criterio, rule="greater",
)
for hook in cfg.custom_hooks:
    if hook["type"] == "PipelineSwitchHook":
        hook["switch_epoch"] = 90

cfg.custom_hooks.append(dict(
    type="EarlyStoppingHook", monitor=criterio, rule="greater",
    min_delta=0.0, patience=20, strict=True,
))
cfg.load_from = (
    "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
    "rtmdet-ins_s_8xb32-300e_coco/"
    "rtmdet-ins_s_8xb32-300e_coco_20221121_212604-fdc5d7ec.pth"
)
cfg.resume = False
cfg.launcher = "none"

if modo == "prueba":
    cfg.work_dir = str(salidas / "prueba_corta")
    cfg.train_cfg.max_epochs = 1
    cfg.train_dataloader.dataset.indices = 16
    cfg.val_dataloader.dataset.indices = 4
    cfg.default_hooks.checkpoint = None
    cfg.default_hooks.logger.interval = 1
else:
    corrida = salidas / "corrida_final"
    if (corrida / "last_checkpoint").exists():
        raise RuntimeError(f"Ya hay un checkpoint en {corrida}")
    cfg.work_dir = str(corrida)

Runner.from_cfg(cfg).train()
print("Prueba corta completa" if modo == "prueba" else "Entrenamiento completo")
''', encoding="utf-8")

import os

def correr_rtmdet(modo):
    entorno = {**os.environ, "MPLBACKEND": "Agg"}
    subprocess.run(
        [
            str(python_rtmdet), str(script_rtmdet), str(repo_rtmdet),
            str(coco_rtmdet), str(salidas_rtmdet), modo,
        ],
        cwd=repo_rtmdet,
        env=entorno,
        check=True,
    )

#correr_rtmdet("prueba")


# %% R6
# Celda de Kaggle para ejecutar después de la preparación de R0 a R5.
# R5 debe generar ejecutar_rtmdet.py y metricas_gingivitis.py.

import os
import subprocess
from pathlib import Path
from textwrap import indent

import matplotlib.pyplot as plt
import pandas as pd

raiz = Path('/kaggle/working/RTMDet_Ins_S')
entorno = Path('/tmp/rtmdet_gingivitis/entorno')
python = entorno / 'bin' / 'python'
repo = entorno.parent / 'mmdetection'
origen = raiz / 'ejecutar_rtmdet.py'
salida = raiz / 'corrida_con_perdida_val'
coco = raiz / 'coco'
cabeza = entorno / 'lib/python3.11/site-packages/mmdet/models/dense_heads/rtmdet_ins_head.py'

requeridos = [python, repo, origen, raiz / 'metricas_gingivitis.py', cabeza]
requeridos += [coco / f'{split}.json' for split in ('train', 'valid', 'test')]
faltantes = [str(ruta) for ruta in requeridos if not ruta.exists()]
if faltantes:
    raise FileNotFoundError('Archivos de R0–R5 pendientes: ' + ', '.join(faltantes))
if salida.exists():
    raise FileExistsError(f'Ya existe {salida}. Revisa sus archivos antes de lanzar otra corrida.')

lineas = origen.read_text(encoding='utf-8').splitlines(keepends=True)
llamadas = [i for i, linea in enumerate(lineas)
            if linea.strip() == 'Runner.from_cfg(cfg).train()']
if len(llamadas) != 1:
    raise RuntimeError('Se esperaba una llamada Runner.from_cfg(cfg).train() en el script de R5.')

# Evita el pico de VRAM validando el redimensionado por grupos de máscaras.
# Los factores de escala corresponden a ancho y alto, respectivamente.
codigo = cabeza.read_text(encoding='utf-8')
marca = 'for lote in mask_logits.split(8, dim=1):'
if marca not in codigo:
    inicio = "            if rescale:\n                ori_h, ori_w = img_meta['ori_shape'][:2]\n"
    fin = '            results.masks = masks\n'
    antes, separador, resto = codigo.partition(inicio)
    bloque, cierre, despues = resto.partition(fin)
    if not separador or not cierre or 'mask_logits = F.interpolate(' not in bloque:
        raise RuntimeError('No se encontró el bloque de máscaras esperado en MMDetection.')

    reemplazo = """                alto = math.ceil(mask_logits.shape[-2] * scale_factor[1])
                ancho = math.ceil(mask_logits.shape[-1] * scale_factor[0])
                mascaras = []
                for lote in mask_logits.split(8, dim=1):
                    logits = F.interpolate(
                        lote, size=(alto, ancho), mode='bilinear',
                        align_corners=False,
                    )[..., :ori_h, :ori_w]
                    mascaras.append(logits.sigmoid().squeeze(0) > cfg.mask_thr_binary)
                masks = torch.cat(mascaras, dim=0)
            else:
                masks = mask_logits.sigmoid().squeeze(0) > cfg.mask_thr_binary
"""
    codigo = antes + inicio + reemplazo + fin + despues
    compile(codigo, str(cabeza), 'exec')
    cabeza.write_text(codigo, encoding='utf-8')

hook = '''import csv
import math
from copy import deepcopy
from pathlib import Path
from statistics import fmean

import torch
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from mmengine.runner import Runner


@HOOKS.register_module()
class PerdidaMascarasPorEpoca(Hook):
    def __init__(self):
        self.loader = None

    def before_train_epoch(self, runner):
        self.suma_train = 0.0
        self.n_train = 0

    def after_train_iter(self, runner, batch_idx, data_batch, outputs):
        n = len(data_batch['data_samples'])
        self.suma_train = self.suma_train + outputs['loss_mask'].detach().float() * n
        self.n_train += n

    @torch.no_grad()
    def after_val_epoch(self, runner, metrics):
        # Esta llamada ocurre antes de que EMAHook restaure los pesos de entrenamiento.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            if self.loader is None:
                val_cfg = deepcopy(runner.cfg.val_dataloader)
                val_cfg.num_workers = 0
                val_cfg.persistent_workers = False
                pipeline = val_cfg.dataset.pipeline
                i = next(i for i, paso in enumerate(pipeline) if paso['type'] == 'LoadAnnotations')
                anotaciones = pipeline.pop(i)
                anotaciones.update(with_mask=True, poly2mask=False)
                pipeline.insert(1, anotaciones)
                self.loader = Runner.build_dataloader(val_cfg, seed=runner.seed)

            valores = []
            for lote in self.loader:
                datos = runner.model.data_preprocessor(lote, training=False)
                perdida = runner.model(**datos, mode='loss')['loss_mask'].item()
                valores.append(perdida)

        if len(valores) != 90 or not all(map(math.isfinite, valores)):
            raise RuntimeError('Se esperaban 90 pérdidas de validación finitas.')

        train = self.suma_train.item() / self.n_train
        valid = fmean(valores)
        map_val = float(metrics['mascaras/mask_mAP50_95'])
        ruta = Path(runner.work_dir) / 'curvas_perdida.csv'
        nueva = not ruta.exists()
        with ruta.open('a', newline='', encoding='utf-8') as archivo:
            tabla = csv.writer(archivo)
            if nueva:
                tabla.writerow(['epoch', 'train_mask_loss', 'val_mask_loss', 'val_mask_mAP50_95'])
            tabla.writerow([runner.epoch, train, valid, map_val])

        print(f'Época {runner.epoch} | loss train {train:.6f} | loss val {valid:.6f}', flush=True)
'''

modulo = raiz / 'perdida_rtmdet_por_epoca.py'
compile(hook, str(modulo), 'exec')
modulo.write_text(hook, encoding='utf-8')

i = llamadas[0]
sangria = lineas[i][:len(lineas[i]) - len(lineas[i].lstrip())]
ajustes = (
    'import perdida_rtmdet_por_epoca\n'
    f'cfg.work_dir = {str(salida)!r}\n'
    "cfg.custom_imports['imports'].append('perdida_rtmdet_por_epoca')\n"
    "cfg.custom_hooks.append(dict(type='PerdidaMascarasPorEpoca', priority=48))\n"
)
lineas.insert(i, indent(ajustes, sangria))
script = raiz / 'ejecutar_rtmdet_con_curvas.py'
codigo = ''.join(lineas)
compile(codigo, str(script), 'exec')
script.write_text(codigo, encoding='utf-8')

subprocess.run(
    [str(python), '-u', str(script), str(repo), str(coco), str(raiz), 'entrenar'],
    cwd=raiz,
    env={**os.environ, 'MPLBACKEND': 'Agg', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
    check=True,
)

curvas = pd.read_csv(salida / 'curvas_perdida.csv')
if curvas.empty or curvas['epoch'].tolist() != list(range(1, len(curvas) + 1)):
    raise RuntimeError('El CSV debe contener una fila por época completada.')

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(curvas['epoch'], curvas['train_mask_loss'], color='#236477', label='Entrenamiento')
ax.plot(curvas['epoch'], curvas['val_mask_loss'], '--', color='#A65E3B', label='Validación')
ax.set(title='C. RTMDet-Ins-S', xlabel='Época', ylabel='Pérdida de máscara', ylim=(0, None))
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(salida / 'curva_perdida_rtmdet.png', dpi=400, bbox_inches='tight')
plt.show()
print(f'Archivos guardados en {salida}')


# %% R7
# Kaggle: pega este archivo completo en una celda nueva.
# Indica el nombre exacto para usar la misma foto que en los otros paneles.
NOMBRE_IMAGEN_TEST = None
UMBRAL_VISUAL = 0.25

import csv
import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

from IPython.display import Image, display

raiz = Path("/kaggle/working/RTMDet_Ins_S")
entorno = Path("/tmp/rtmdet_gingivitis/entorno")
python = entorno / "bin/python"
anotaciones = raiz / "coco/test.json"
evaluador = raiz / "metricas_gingivitis.py"
faltantes = [str(ruta) for ruta in (python, anotaciones, evaluador) if not ruta.is_file()]
if faltantes:
    raise FileNotFoundError(
        "Ejecuta las celdas R0–R5 en esta sesión para preparar el entorno y el test. "
        f"Faltan: {', '.join(faltantes)}"
    )

nombre_checkpoint = "best_mascaras_mask_mAP50_95_epoch_52.pth"
corrida = raiz / "corrida_con_perdida_val"


def corrida_completa(carpeta):
    return (
        (carpeta / nombre_checkpoint).is_file()
        and (carpeta / "curvas_perdida.csv").is_file()
        and len(list(carpeta.glob("rtmdet*.py"))) == 1
    )


def localizar_corrida(entrada, preferida):
    if corrida_completa(preferida):
        return preferida

    candidatas = sorted({
        ruta.parent for ruta in entrada.rglob(nombre_checkpoint)
        if corrida_completa(ruta.parent)
    })
    if len(candidatas) == 1:
        return candidatas[0]
    if candidatas:
        raise ValueError("Hay varias copias de R6 en Input. Deja adjuntada una sola.")

    paquetes = sorted(entrada.rglob("RTMDet_R6_epoca52.zip"))
    if len(paquetes) != 1:
        raise FileNotFoundError(
            "Adjunta RTMDet_R6_epoca52.zip desde Upload o agrega la salida guardada de R6."
        )
    nombres = (nombre_checkpoint, "curvas_perdida.csv", "rtmdet_config_epoch_52.py")
    miembros = [f"corrida_con_perdida_val/{nombre}" for nombre in nombres]
    carpeta_temporal = preferida.parent / "entrada_evaluacion_rtmdet"
    with ZipFile(paquetes[0]) as paquete:
        if any(miembro not in paquete.namelist() for miembro in miembros):
            raise ValueError("El ZIP no contiene los tres archivos esperados de R6.")
        paquete.extractall(path=carpeta_temporal, members=miembros)
    return carpeta_temporal / "corrida_con_perdida_val"


corrida = localizar_corrida(Path("/kaggle/input"), corrida)

configuraciones = sorted(corrida.glob("rtmdet*.py"))
if len(configuraciones) != 1:
    raise FileNotFoundError(f"Se esperaba un archivo rtmdet*.py en {corrida}")

with (corrida / "curvas_perdida.csv").open(newline="") as archivo:
    curvas = list(csv.DictReader(archivo))
mejor_epoca = int(max(curvas, key=lambda fila: float(fila["val_mask_mAP50_95"]))["epoch"])
if nombre_checkpoint != f"best_mascaras_mask_mAP50_95_epoch_{mejor_epoca}.pth":
    raise ValueError("El checkpoint no coincide con la mejor época del CSV de curvas.")

# Reutiliza el ajuste de memoria de R6 si se abrió una sesión nueva.
cabeza = entorno / "lib/python3.11/site-packages/mmdet/models/dense_heads/rtmdet_ins_head.py"
codigo_cabeza = cabeza.read_text(encoding="utf-8")
if "for lote in mask_logits.split(8, dim=1):" not in codigo_cabeza:
    inicio = "            if rescale:\n                ori_h, ori_w = img_meta['ori_shape'][:2]\n"
    cierre = "            results.masks = masks\n"
    antes, separador, resto = codigo_cabeza.partition(inicio)
    bloque, separador_final, despues = resto.partition(cierre)
    if not separador or not separador_final or "mask_logits = F.interpolate(" not in bloque:
        raise RuntimeError("La cabeza de RTMDet difiere de la versión usada en R6.")
    ajuste = """                alto = math.ceil(mask_logits.shape[-2] * scale_factor[1])
                ancho = math.ceil(mask_logits.shape[-1] * scale_factor[0])
                mascaras = []
                for lote in mask_logits.split(8, dim=1):
                    logits = F.interpolate(
                        lote, size=(alto, ancho), mode='bilinear',
                        align_corners=False,
                    )[..., :ori_h, :ori_w]
                    mascaras.append(logits.sigmoid().squeeze(0) > cfg.mask_thr_binary)
                masks = torch.cat(mascaras, dim=0)
            else:
                masks = mask_logits.sigmoid().squeeze(0) > cfg.mask_thr_binary
"""
    codigo_cabeza = antes + inicio + ajuste + cierre + despues
    compile(codigo_cabeza, str(cabeza), "exec")
    cabeza.write_text(codigo_cabeza, encoding="utf-8")

salida = raiz / "evaluacion_corrida_con_perdida_val"
salida.mkdir(parents=True, exist_ok=True)

codigo = r'''
import csv
import json
import sys
from pathlib import Path

import mmcv
import numpy as np
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.utils import register_all_modules
from PIL import Image, ImageChops, ImageFilter

config_path, checkpoint, anotaciones, salida = map(Path, sys.argv[1:5])
nombre, umbral, mejor_epoca, epocas = sys.argv[5:]
umbral = float(umbral)
if not 0 <= umbral <= 1:
    raise ValueError("UMBRAL_VISUAL debe estar entre 0 y 1.")

datos = json.loads(anotaciones.read_text(encoding="utf-8"))
imagenes = sorted(datos["images"], key=lambda imagen: imagen["id"])
if len(imagenes) != 72:
    raise ValueError(f"Se esperaban 72 imágenes en test; se encontraron {len(imagenes)}.")

if nombre:
    candidatas = [imagen for imagen in imagenes
                  if nombre in (imagen["file_name"], Path(imagen["file_name"]).name)]
    if len(candidatas) != 1:
        raise ValueError(f"El nombre debe identificar una sola imagen de test: {nombre}")
    seleccion = candidatas[0]
else:
    seleccion = imagenes[0]


class GuardarEjemplo(Hook):
    def __init__(self):
        self.imagen = None
        self.total = 0

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        for resultado in outputs:
            if int(resultado.img_id) != int(seleccion["id"]):
                continue
            pixeles = mmcv.imread(resultado.img_path, channel_order="rgb")
            imagen = Image.fromarray(pixeles)
            pred = resultado.pred_instances
            mascaras = pred.masks[pred.scores >= umbral].detach().cpu().numpy()
            for region in mascaras:
                mascara = Image.fromarray(region.astype(np.uint8) * 255)
                if mascara.size != imagen.size:
                    raise ValueError("La máscara y la fotografía tienen tamaños distintos.")
                contorno = ImageChops.subtract(mascara, mascara.filter(ImageFilter.MinFilter(3)))
                imagen.paste((105, 50, 145), mask=mascara.point(lambda valor: int(valor * 0.28)))
                imagen.paste((76, 33, 112), mask=contorno)
            self.imagen = imagen
            self.total = len(mascaras)


register_all_modules()
cfg = Config.fromfile(config_path, import_custom_modules=False)
cfg.custom_imports.imports = [
    modulo for modulo in cfg.custom_imports.imports if modulo != "perdida_rtmdet_por_epoca"
]
import_modules_from_strings(**cfg.custom_imports)
cfg.custom_hooks = [
    hook for hook in cfg.custom_hooks if hook["type"] != "PerdidaMascarasPorEpoca"
]
cfg.test_dataloader.dataset.ann_file = str(anotaciones)
cfg.test_evaluator.ann_file = str(anotaciones)
cfg.load_from = str(checkpoint)
cfg.resume = False
cfg.work_dir = str(salida)

ejemplo = GuardarEjemplo()
runner = Runner.from_cfg(cfg)
runner.register_hook(ejemplo)
metricas = runner.test()

fila = dict(split="test", modelo="RTMDet-Ins-S", mejor_epoca=int(mejor_epoca),
            epocas_ejecutadas=int(epocas))
for nombre_metrica in (
    "mask_mAP50", "mask_mAP50_95", "mask_precision_ultralytics", "mask_recall_ultralytics",
):
    fila[nombre_metrica] = float(metricas[f"mascaras/{nombre_metrica}"])
with (salida / "metricas_finales-rtmdet_ins_s.csv").open("w", newline="", encoding="utf-8") as archivo:
    escritor = csv.DictWriter(archivo, fieldnames=list(fila))
    escritor.writeheader()
    escritor.writerow(fila)

if ejemplo.imagen is None:
    raise RuntimeError("El evaluador no entregó la fotografía de prueba seleccionada.")
ejemplo.imagen.save(salida / "figura_6C_rtmdet.png")
print(f"Fotografía de test: {Path(seleccion['file_name']).name}")
print(f"Máscaras mostradas: {ejemplo.total} (umbral visual: {umbral})")
'''

subprocess.run(
    [str(python), "-u", "-c", codigo, str(configuraciones[0]), str(corrida / nombre_checkpoint),
     str(anotaciones), str(salida), NOMBRE_IMAGEN_TEST or "", str(UMBRAL_VISUAL),
     str(mejor_epoca), str(len(curvas))],
    cwd=raiz,
    env={**os.environ, "MPLBACKEND": "Agg", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    check=True,
)

tabla = salida / "metricas_finales-rtmdet_ins_s.csv"
print(tabla.read_text(encoding="utf-8").strip())
print(f"Archivos en {salida}")
display(Image(filename=str(salida / "figura_6C_rtmdet.png")))
