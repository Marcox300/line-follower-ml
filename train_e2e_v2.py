# %% [markdown]
# # End-to-End Visual Control con PyTorch (PilotNet) — v2
# Cambios respecto a v1:
#   - Tronco denso 200-200 y DOS cabezas separadas (50 neuronas para v, 50 para w)
#   - Balanceo de rectas/curvas (muestreo ponderado en entrenamiento y métricas ponderadas
#     en validación/prueba)
#   - Test fijo de 1000 imágenes (estratificado)
#   - Entrenamiento duplicado con imágenes espejo (w -> -w), cargadas en paralelo (workers)
# Se ejecuta entero con:  python train_e2e_v2.py   (o por celdas en VS Code)

# %% Importaciones y constantes
import os
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

SEED = 123
BATCH_SIZE = 128
NUM_EPOCHS = 60
LEARNING_RATE = 1e-3
PATIENCE = 10
NUM_OUTPUTS = 2  # (v, w)

# --- Arquitectura
TRUNK_HIDDEN = [200, 200]  # capas densas compartidas
HEAD_HIDDEN = 50  # neuronas de la capa oculta de cada cabeza (una para v, otra para w)

# --- Datos
DATA_DIR = "e2e-visual-control-combined-dataset"
OUT_DIR = "salida_v2"
CACHE_DIR = "salida"  # reutiliza la caché de imágenes del entrenamiento anterior
MAX_SAMPLES = 0  # 0 = todo; p. ej. 3000 para una prueba rápida
TEST_SIZE = 1000  # imágenes reservadas para la prueba final
VALID_SIZE = 4000

AUGMENT = True  # brillo/contraste aleatorio
MIRROR_AUGMENT = True  # duplica el entrenamiento con imágenes espejo (w -> -w)
NUM_WORKERS = 4  # procesos en paralelo para cargar/voltear imágenes
BALANCE_POWER = 0.5  # 0 = sin balancear, 1 = rectas y curvas con el mismo peso total

# Tamaño de entrada y recorte (en una imagen de 480 px de alto).
# Si cambias CROP_TOP o el tamaño, hay que repetirlo en el simulador.
IMG_W, IMG_H = 200, 66
CROP_TOP = 120

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
print("Dispositivo:", device)


# %% Preprocesado (DEBE ser idéntico en el código del simulador)
def preprocess(img_bgr):
    """Imagen BGR original -> uint8 (IMG_H, IMG_W, 3) BGR."""
    top = int(CROP_TOP * img_bgr.shape[0] / 480)
    img = img_bgr[top:, :, :]
    return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


def normalize(x):
    """uint8/float 0-255 (N,3,H,W) -> [-1, 1]."""
    return ((x.float() / 255.0) - 0.5) * 2


# %% Obtener el dataset (CSV + imágenes)
def find_csv(names):
    for n in names:
        p = os.path.join(DATA_DIR, n)
        if os.path.isfile(p):
            return p
    return None


main_csv = find_csv(["label.csv", "train.csv"])
adj_csv = find_csv(["adjustment_data.csv", "adjustment_label.csv"])
assert main_csv, f"No encuentro label.csv ni train.csv en {DATA_DIR}"

df = pd.read_csv(main_csv)
if adj_csv:
    df = pd.concat([df, pd.read_csv(adj_csv)], ignore_index=True)
    print("Añadido adjustment data:", adj_csv)
if MAX_SAMPLES:
    df = df.sample(MAX_SAMPLES, random_state=SEED).reset_index(drop=True)

paths = [os.path.join(DATA_DIR, p) for p in df["image"]]
y = df[["v", "w"]].to_numpy(dtype=np.float32)
print("Muestras:", len(paths))


def read_one(path):
    img = cv2.imread(path)  # BGR, igual que HAL.getImage()
    if img is None:
        raise FileNotFoundError(path)
    return preprocess(img)


# La caché con CROP_TOP=120 conserva el nombre antiguo, así se reutiliza la anterior.
suffix = "" if CROP_TOP == 120 else f"_crop{CROP_TOP}"
cache = os.path.join(CACHE_DIR, f"cache_{len(paths)}{suffix}.npy")
if os.path.isfile(cache):
    X = np.load(cache)
    print("Imágenes cargadas desde caché:", cache)
else:
    print("Leyendo imágenes (la primera vez tarda)...")
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(read_one, paths)))
    np.save(cache, X)
assert X.shape[1:3] == (IMG_H, IMG_W), f"La caché {cache} tiene otro tamaño: {X.shape}"
X = X.transpose(0, 3, 1, 2)  # N, 3, H, W (uint8)
print("X:", X.shape, X.dtype, "| y:", y.shape)


# %% Estratos (rectas / curvas / velocidad) para balancear y repartir los datos
def make_strata(y):
    """Estrato = (|w| por tramos) x (v lento / v rápido). Usa |w| para que el espejo
    caiga en el mismo estrato."""
    w_bin = np.digitize(np.abs(y[:, 1]), [0.15, 0.5, 1.0, 1.5, 2.0])  # 0..5
    v_bin = (y[:, 0] > 4.05).astype(int)
    return w_bin * 2 + v_bin


strata = make_strata(y)
counts = np.bincount(strata)
print("Muestras por estrato:", dict(enumerate(counts.tolist())))
# Peso por muestra: más peso a los estratos raros (curvas cerradas)
sample_weight = 1.0 / counts[strata].astype(np.float64) ** BALANCE_POWER


# %% Ejemplos de imágenes y distribución de las etiquetas
fig, axes = plt.subplots(2, 5, figsize=(14, 3.5))
for ax, i in zip(axes.flat, np.random.choice(len(X), 10, replace=False)):
    ax.imshow(X[i].transpose(1, 2, 0)[:, :, ::-1])
    ax.set_title(f"v={y[i, 0]:.1f}  w={y[i, 1]:.2f}", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ejemplos.png"), dpi=120)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 3))
axes[0].hist(y[:, 0], bins=40)
axes[0].set_title("Velocidad lineal v")
axes[1].hist(y[:, 1], bins=40)
axes[1].set_title("Velocidad angular w")
axes[2].hist(y[:, 1], bins=40, weights=sample_weight / sample_weight.sum())
axes[2].set_title(f"w tras balancear (BALANCE_POWER={BALANCE_POWER})")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "distribucion_etiquetas.png"), dpi=120)
plt.close(fig)


# %% División: prueba (1000) / validación / entrenamiento, estratificada
def stratified_split(idx, test_size, seed):
    try:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=strata[idx])
    except ValueError:  # algún estrato con muy pocas muestras (p. ej. con MAX_SAMPLES)
        return train_test_split(idx, test_size=test_size, random_state=seed)


idx = np.arange(len(X))
idx_temp, idx_test = stratified_split(idx, min(TEST_SIZE, len(idx) // 5), SEED)
idx_train, idx_valid = stratified_split(idx_temp, min(VALID_SIZE, len(idx_temp) // 5), SEED)

# Normalizar etiquetas con estadísticas de entrenamiento.
# w_mean = 0 para que el espejo (w -> -w) sea exacto también en escala normalizada.
y_mean = y[idx_train].mean(axis=0)
y_std = y[idx_train].std(axis=0)
y_mean[1] = 0.0
y_norm = (y - y_mean) / y_std
with open(os.path.join(OUT_DIR, "norm_stats.json"), "w") as f:
    json.dump({"y_mean": y_mean.tolist(), "y_std": y_std.tolist()}, f)

print(f"Entrenamiento: {len(idx_train)}"
      f"{' (x2 con espejo)' if MIRROR_AUGMENT else ''}, "
      f"Validación: {len(idx_valid)}, Prueba: {len(idx_test)}")
print("Media (v, w):", y_mean, "| Desv. típica (v, w):", y_std)


# %% Dataset y DataLoaders
class DrivingDataset(Dataset):
    """Devuelve (imagen uint8, etiqueta normalizada, peso). Con mirror=True el dataset
    tiene el doble de longitud: la 2ª mitad son las imágenes volteadas con w -> -w."""

    def __init__(self, X, y, weight, mirror=False):
        self.X = torch.from_numpy(X)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.weight = torch.tensor(weight, dtype=torch.float32)
        self.n = len(self.X)
        self.mirror = mirror
        self.flip_sign = torch.tensor([1.0, -1.0])

    def __len__(self):
        return self.n * 2 if self.mirror else self.n

    def __getitem__(self, i):
        j = i % self.n
        x, t = self.X[j], self.y[j]
        if self.mirror and i >= self.n:
            x = x.flip(-1)  # volteo horizontal
            t = t * self.flip_sign
        return x, t, self.weight[j]


def eval_weights(w):  # normalizado a media 1 dentro de cada conjunto
    return w / w.mean()


train_set = DrivingDataset(X[idx_train], y_norm[idx_train], sample_weight[idx_train],
                           mirror=MIRROR_AUGMENT)
valid_set = DrivingDataset(X[idx_valid], y_norm[idx_valid], eval_weights(sample_weight[idx_valid]))
test_set = DrivingDataset(X[idx_test], y_norm[idx_test], eval_weights(sample_weight[idx_test]))

# Muestreo ponderado: ve más curvas que rectas. El espejo tiene el mismo peso que el original.
train_w = sample_weight[idx_train]
if MIRROR_AUGMENT:
    train_w = np.concatenate([train_w, train_w])
sampler = WeightedRandomSampler(torch.tensor(train_w, dtype=torch.double),
                                num_samples=len(train_set), replacement=True)

loader_kw = dict(num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                 persistent_workers=NUM_WORKERS > 0)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True,
                          **loader_kw)
valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)


# %% Modelo: PilotNet con tronco 200-200 y cabezas separadas para v y w
class PilotNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2), nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2), nn.ELU(),
            nn.Conv2d(36, 48, 5, stride=2), nn.ELU(),
            nn.Conv2d(48, 64, 3), nn.ELU(),
            nn.Conv2d(64, 64, 3), nn.ELU(),
        )
        with torch.no_grad():  # tamaño aplanado calculado automáticamente
            in_size = self.features(torch.zeros(1, 3, IMG_H, IMG_W)).numel()

        layers = [nn.Flatten(), nn.Dropout(0.3)]
        for h in TRUNK_HIDDEN:
            layers += [nn.Linear(in_size, h), nn.ELU()]
            in_size = h
        self.trunk = nn.Sequential(*layers)

        def make_head():
            return nn.Sequential(nn.Linear(in_size, HEAD_HIDDEN), nn.ELU(),
                                 nn.Linear(HEAD_HIDDEN, 1))

        self.head_v = make_head()
        self.head_w = make_head()

    def forward(self, x):
        z = self.trunk(self.features(x))
        return torch.cat([self.head_v(z), self.head_w(z)], dim=1)  # (N, 2) = (v, w)


model = PilotNet().to(device)
print(model)
print("Parámetros:", sum(p.numel() for p in model.parameters()))


# %% Pérdida, optimizador y evaluación
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
y_std_t = torch.tensor(y_std, device=device)


def augment_batch(x):
    """Brillo/contraste aleatorio por imagen (x en [-1, 1])."""
    alpha = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    beta = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(-0.2, 0.2)
    return (x * alpha + beta).clamp(-1, 1)


def evaluate(model, loader):
    """Devuelve:
       - MSE normalizado PONDERADO (rectas y curvas con peso equilibrado)
       - MAE de v y de w (unidades reales, sin ponderar)
       - MAE de w solo en curvas (|w| > 0.5)"""
    model.eval()
    se, sw, n = 0.0, 0.0, 0
    abs_err = torch.zeros(NUM_OUTPUTS, device=device)
    curve_abs, n_curve = 0.0, 0
    with torch.no_grad():
        for x_batch, y_batch, wt in loader:
            x_batch = normalize(x_batch.to(device))
            y_batch, wt = y_batch.to(device), wt.to(device)
            pred = model(x_batch)
            per_sample = ((pred - y_batch) ** 2).mean(dim=1)
            se += (per_sample * wt).sum().item()
            sw += wt.sum().item()
            err_real = (pred - y_batch).abs() * y_std_t
            abs_err += err_real.sum(dim=0)
            n += y_batch.size(0)
            curve = (y_batch[:, 1] * y_std_t[1]).abs() > 0.5
            curve_abs += err_real[curve, 1].sum().item()
            n_curve += curve.sum().item()
    mae = (abs_err / n).cpu().numpy()
    return se / sw, mae[0], mae[1], curve_abs / max(n_curve, 1)


# %% Bucle de entrenamiento
hist = {"train": [], "valid": [], "mae_w": [], "mae_w_curve": []}
best_valid, epochs_without_improvement = float("inf"), 0
best_path = os.path.join(OUT_DIR, "best.pt")

for epoch in range(NUM_EPOCHS):
    model.train()
    train_sum, seen = 0.0, 0

    for x_batch, y_batch, _ in train_loader:
        x_batch = normalize(x_batch.to(device, non_blocking=True))
        y_batch = y_batch.to(device, non_blocking=True)
        if AUGMENT:
            x_batch = augment_batch(x_batch)

        optimizer.zero_grad()
        loss = criterion(model(x_batch), y_batch)
        loss.backward()
        optimizer.step()

        train_sum += loss.item() * y_batch.size(0)
        seen += y_batch.size(0)

    train_mse = train_sum / seen
    valid_mse, mae_v, mae_w, mae_w_curve = evaluate(model, valid_loader)
    scheduler.step(valid_mse)

    hist["train"].append(train_mse)
    hist["valid"].append(valid_mse)
    hist["mae_w"].append(mae_w)
    hist["mae_w_curve"].append(mae_w_curve)

    print(
        f"Época {epoch + 1:02d}/{NUM_EPOCHS} | Entrenamiento: MSE {train_mse:.4f} | "
        f"Validación (ponderada): MSE {valid_mse:.4f}, MAE v {mae_v:.3f}, "
        f"MAE w {mae_w:.3f}, MAE w en curvas {mae_w_curve:.3f}"
    )

    if valid_mse < best_valid:
        best_valid, epochs_without_improvement = valid_mse, 0
        torch.save(model.state_dict(), best_path)
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            print("Early stopping: la validación ya no mejora.")
            break


# %% Curvas de entrenamiento
epochs = range(1, len(hist["train"]) + 1)
plt.figure(figsize=(6, 4))
plt.plot(epochs, hist["train"], label="Entrenamiento")
plt.plot(epochs, hist["valid"], label="Validación (ponderada)")
plt.xlabel("Época")
plt.ylabel("MSE normalizado")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "curva_perdida.png"), dpi=120)
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(epochs, hist["mae_w"], label="MAE w (todo)")
plt.plot(epochs, hist["mae_w_curve"], label="MAE w (solo curvas, |w|>0.5)")
plt.xlabel("Época")
plt.ylabel("MAE de w (rad/s)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "curva_mae.png"), dpi=120)
plt.close()


# %% Prueba final (1000 imágenes que el modelo nunca ha visto)
model.load_state_dict(torch.load(best_path, map_location=device))
test_mse, test_mae_v, test_mae_w, test_mae_w_curve = evaluate(model, test_loader)
print(f"MSE en prueba (ponderado): {test_mse:.4f}")
print(f"MAE en prueba: v = {test_mae_v:.3f}, w = {test_mae_w:.3f}, "
      f"w en curvas = {test_mae_w_curve:.3f}")

model.eval()
preds = []
with torch.no_grad():
    for x_batch, _, _ in test_loader:
        preds.append(model(normalize(x_batch.to(device))).cpu().numpy())
pred_real = np.concatenate(preds) * y_std + y_mean
true_real = y[idx_test]
r2 = 1 - ((pred_real - true_real) ** 2).sum(0) / ((true_real - true_real.mean(0)) ** 2).sum(0)
print(f"R² en prueba: v = {r2[0]:.3f}, w = {r2[1]:.3f}")

err_w = np.abs(pred_real[:, 1] - true_real[:, 1])
worst = np.argsort(err_w)[::-1][:25]
fig, axes = plt.subplots(5, 5, figsize=(11, 8))
for ax in axes.flat:
    ax.axis("off")
for ax, k in zip(axes.flat, worst):
    ax.imshow(X[idx_test[k]].transpose(1, 2, 0)[:, :, ::-1])
    ax.set_title(f"w real {true_real[k, 1]:.2f} · pred {pred_real[k, 1]:.2f}", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "peores_errores.png"), dpi=120)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
for ax, k, name in zip(axes, (0, 1), ("v", "w")):
    ax.scatter(true_real[:, k], pred_real[:, k], s=4, alpha=0.3)
    lim = [true_real[:, k].min(), true_real[:, k].max()]
    ax.plot(lim, lim, "r--")
    ax.set_xlabel(f"{name} real")
    ax.set_ylabel(f"{name} predicho")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "real_vs_predicho.png"), dpi=120)
plt.close(fig)


# %% Exportar a ONNX (con normalización dentro del grafo)
class ExportWrapper(nn.Module):
    """Entrada: BGR 0-255 float32 [N,3,66,200]. Salida: (v, w) reales."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        x = ((x / 255.0) - 0.5) * 2  # igual que normalize()
        return self.net(x) * self.std + self.mean


model.cpu().eval()
wrapper = ExportWrapper(model, y_mean, y_std).eval()
onnx_path = os.path.join(OUT_DIR, "model.onnx")
dummy = torch.zeros(1, 3, IMG_H, IMG_W)
export_kw = dict(
    input_names=["input"],
    output_names=["output"],
    opset_version=13,
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)
try:
    # Exportador clásico: guarda los pesos DENTRO del .onnx (el nuevo los separa en un .data)
    torch.onnx.export(wrapper, dummy, onnx_path, dynamo=False, **export_kw)
except TypeError:  # PyTorch antiguo sin el parámetro "dynamo" (ya usa el exportador clásico)
    torch.onnx.export(wrapper, dummy, onnx_path, **export_kw)

# Garantiza UN solo archivo: si hubiera pesos externos, los incrusta y borra el .data
import onnx

onnx.save_model(onnx.load(onnx_path), onnx_path, save_as_external_data=False)
if os.path.isfile(onnx_path + ".data"):
    os.remove(onnx_path + ".data")
print(f"Tamaño de {onnx_path}: {os.path.getsize(onnx_path) / 1024:.0f} KB "
      "(debe ser ~1700 KB, con los pesos incluidos)")

with open(os.path.join(OUT_DIR, "model_info.json"), "w") as f:
    json.dump(
        {"img_w": IMG_W, "img_h": IMG_H, "crop_top_480": CROP_TOP,
         "y_mean": y_mean.tolist(), "y_std": y_std.tolist()},
        f, indent=2,
    )
print("Modelo exportado en", onnx_path)

try:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    sample = X[idx_test[:4]].astype(np.float32)
    out_onnx = sess.run(None, {"input": sample})[0]
    with torch.no_grad():
        out_torch = wrapper(torch.from_numpy(sample)).numpy()
    print("Diferencia máx. ONNX vs PyTorch:", np.abs(out_onnx - out_torch).max())
except ImportError:
    print("(instala onnxruntime para verificar el ONNX)")