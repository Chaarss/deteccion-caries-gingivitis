# Detección de caries y segmentación de gingivitis

Código de los experimentos del artículo de Seminario II «Sistema basado en visión computacional para la detección preliminar de afecciones dentales mediante imágenes digitales».

| Módulo | Modelo | Archivo | Entorno |
| --- | --- | --- | --- |
| Caries | YOLOv8s | [Código](caries/00_yolov8s_referencia_oclusal.py) | Google Colab |
| Caries | Faster R-CNN con ResNet50-FPN | [Código](caries/01_fasterrcnn_resnet50fpn_oclusal.py) | Google Colab |
| Caries | RetinaNet con ResNet50-FPN | [Código](caries/02_retinanet_resnet50fpn_oclusal.py) | Google Colab |
| Gingivitis | YOLOv8s-seg | [Código](gingivitis/gingivitis_yolov8_entregafinal.py) | Google Colab |
| Gingivitis | Mask R-CNN con ResNet50-FPN | [Código](gingivitis/gingivitis_maskrcnn_entregafinal.py) | Kaggle Notebooks |
| Gingivitis | RTMDet-Ins-S | [Código](gingivitis/gingivitis_rtmdet_entregafinal.py) | Kaggle Notebooks |

El estudio seleccionó Faster R-CNN con ResNet50-FPN para localizar lesiones de caries mediante cajas delimitadoras y RTMDet-Ins-S para segmentar regiones con signos visibles de gingivitis.

## Preparación de los experimentos

Activa una GPU en el entorno indicado y ejecuta los bloques en el orden de cada archivo. Los scripts de Colab montan Google Drive. Ajusta `PROJECT_ROOT` para caries y `DATASET_DRIVE` para YOLOv8s-seg según la ubicación de tus datos.

- **Caries.** Los scripts esperan `caries_occlusal_clean.zip` bajo `00_dataset/`, con las imágenes, las anotaciones y las particiones por paciente usadas en el estudio.
- **Gingivitis.** Los scripts usan las particiones y las etiquetas de segmentación del estudio. En Kaggle, adjunta los datos en `/kaggle/input`. Mask R-CNN y RTMDet-Ins-S verifican el manifiesto de estas particiones.
- **Mask R-CNN.** Usa `REANUDAR = ""` en M2 para comenzar una corrida nueva, o indica la carpeta de un respaldo válido para reanudar. El código conserva el entrenamiento por tramos de hasta diez épocas por sesión. M13 archiva los resultados y requiere indicar la carpeta de la corrida que se desea exportar.
- **RTMDet-Ins-S.** R0–R5 preparan los datos, el entorno y la configuración. R6 entrena el modelo y registra las curvas. R7 evalúa el checkpoint de la época 52 de la corrida del artículo. Para evaluar esa corrida en una sesión nueva, R7 requiere su salida adjunta o el archivo `RTMDet_R6_epoca52.zip`.

Las fotografías originales proceden de [Faizan Ahmed et al. (2025)](https://doi.org/10.1038/s41597-025-05647-9). Los archivos de datos preparados, los checkpoints y las salidas experimentales se gestionan por separado.
