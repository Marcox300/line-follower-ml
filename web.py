import WebGUI
import HAL
import Frequency
import cv2
import numpy as np
import onnxruntime
import traceback
from model import model_path_func

# Enter sequential code!

# --- coincide exactamente con el entrenamiento (train_e2e_v2.py)
IMG_W, IMG_H = 200, 66
CROP_TOP = 120  # píxeles recortados arriba en una imagen de 480 px de alto

# --- Límites de seguridad
V_MIN, V_MAX = -10.0, 40
W_MAX = 40

# --- Solo CPU: descarta problemas de CUDA (el modelo es pequeño y va bien en CPU)
session = onnxruntime.InferenceSession(
    model_path_func("model_recuperacion.onnx"), providers=["CPUExecutionProvider"]
)
input_name = session.get_inputs()[0].name
print("Modelo cargado. Providers:", session.get_providers(), flush=True)
print("Esperando imagen de la cámara...", flush=True)

frames = 0
sin_imagen = 0

while True:
    # Enter iterative code!
    img = HAL.getImage()  # BGR8

    if img is None:
        sin_imagen += 1
        if sin_imagen % 50 == 1:
            print("HAL.getImage() devuelve None (aún no hay imagen)", flush=True)
    else:
        try:
            top = int(CROP_TOP * img.shape[0] / 480)
            x = cv2.resize(img[top:, :, :], (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            x = x.transpose(2, 0, 1)[None].astype(np.float32)  # [1, 3, H, W], BGR, 0-255

            out = session.run(None, {input_name: x})[0][0]
            v = float(np.clip(out[0], V_MIN, V_MAX))
            w = float(np.clip(out[1], -W_MAX, W_MAX))

            HAL.setV(v)
            HAL.setW(w)
            WebGUI.showImage(img)

            frames += 1
            if frames == 1:
                print("Primera imagen:", img.shape, img.dtype, flush=True)
            if frames % 10 == 0:  # no saturar la consola
                print(f"frame {frames}  v={v:.2f}  w={w:.2f}", flush=True)
        except Exception:
            print(traceback.format_exc(), flush=True)

    Frequency.tick()
