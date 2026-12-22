# Seguimiento visual de línea con aprendizaje profundo

Repositorio del proyecto P6. Incluye el código de entrenamiento con PilotNet, la aplicación de inferencia para el coche y los dos datasets propios.

Memoria del proyecto: [P6 — Estudio de aprendizaje neuronal End-to-End para un robot siguelíneas](https://marcox300.github.io/Robotica-De-Servicio/ejercicio6.html).

## Contenido

- `train_e2e_v2.py`: entrena una CNN PilotNet para predecir velocidad lineal (`v`) y angular (`w`).
- `web.py`: ejecuta inferencia con ONNX Runtime y envía las predicciones a los actuadores mediante HAL.
- `e2e-visual-control-combined-dataset/`: CSV del dataset propio base y cinco archivos ZIP con las imágenes de los tres circuitos de entrenamiento, recorridos en ambos sentidos; contiene 50.513 pares imagen-etiqueta.
- `e2e-visual-control-combined-dataset_recuperacion/`: CSV ampliado con 94 ejemplos de recuperación y `recuperacion.zip`; contiene 50.607 pares imagen-etiqueta en total.

El circuito simple no se incluye en estos datasets y se reserva para evaluar el modelo.

## Descomprimir las imágenes

Antes de entrenar, hay que extraer las fotos de los ZIP. Ejecuta los comandos desde la carpeta raíz del repositorio. Para el dataset base:

```bash
for mundo in mundo1 mundo1_2 mundo2 mundo3 mundo3_2; do
  unzip -n "e2e-visual-control-combined-dataset/${mundo}.zip" -d e2e-visual-control-combined-dataset
done
```

Para preparar el dataset con recuperación, hacen falta también las carpetas de los tres circuitos dentro de la carpeta `_recuperacion`. Extrae allí los mismos cinco ZIP del dataset base y, además, descomprime el ZIP añadido `recuperacion.zip` dentro de `_recuperacion`:

```bash
for mundo in mundo1 mundo1_2 mundo2 mundo3 mundo3_2; do
  unzip -n "e2e-visual-control-combined-dataset/${mundo}.zip" -d e2e-visual-control-combined-dataset_recuperacion
done
unzip -n e2e-visual-control-combined-dataset_recuperacion/recuperacion.zip -d e2e-visual-control-combined-dataset_recuperacion
```

Al terminar, `e2e-visual-control-combined-dataset_recuperacion/` debe contener las carpetas `mundo1/`, `mundo1_2/`, `mundo2/`, `mundo3/`, `mundo3_2/` y `recuperacion/`, con las rutas de imágenes que usa su `label.csv`.

## Entrenar con el dataset base

Desde la carpeta del repositorio, ejecuta:

```bash
python train_e2e_v2.py
```

Por defecto, el código lee `e2e-visual-control-combined-dataset/label.csv` y sus imágenes. Los resultados y el modelo exportado se guardan en `salida_v2/`.

## Probar el dataset con recuperación

Para entrenar con el segundo dataset, hay que modificar las constantes al principio de `train_e2e_v2.py`:

```python
DATA_DIR = "e2e-visual-control-combined-dataset_recuperacion"
OUT_DIR = "salida_v2_recuperacion"
CACHE_DIR = "salida_recuperacion"
```

Después, vuelve a ejecutar `python train_e2e_v2.py`. Se recomienda cambiar también `OUT_DIR` y `CACHE_DIR` para conservar separados los resultados y la caché del entrenamiento base.

## Ejecutar la aplicación

`web.py` está preparado para el entorno robótico que proporciona `HAL`, `WebGUI` y `Frequency`. Carga `model_recuperacion.onnx` mediante `model_path_func`, que se importa desde `model.py` del entorno. El script de entrenamiento exporta `model.onnx` dentro de su carpeta de salida; para ejecutar `web.py`, instala el modelo entrenado con el nombre `model_recuperacion.onnx` en la ubicación que resuelva `model_path_func`.

## Datasets grandes

Los archivos ZIP e imágenes PNG están configurados para Git LFS mediante `.gitattributes`. Para clonar o subir los datasets completos, el entorno debe tener Git LFS instalado y acceso a la cuota LFS del remoto.
