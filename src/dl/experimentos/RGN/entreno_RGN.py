import torch
from ultralytics import YOLO

# --- NUEVO: Verificación de GPU ---
print("¿PyTorch detecta alguna GPU?:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Cantidad de GPUs detectadas:", torch.cuda.device_count())
    print("Nombre de la GPU 0:", torch.cuda.get_device_name(0))
else:
    print("ADVERTENCIA: PyTorch no detecta la GPU. Se usará la CPU.")
# ----------------------------------

# Rutas y parámetros...
DATASET_DIR = "/home/userdca/jadavidr/Project/datasets/yolo_RGN"
DATA_YAML = f"{DATASET_DIR}/data.yaml"
# ... resto de tu configuración ...

if __name__ == '__main__':
    model = YOLO("yolo11m.pt")
    
    results = model.train(
        data=DATA_YAML,
        epochs=500,
        imgsz=640,
        batch=16,
        project="YOLO_Training",
        name="YOLO11n_bbox",
        device=0,  # Forzamos el uso de la GPU 0
        mosaic=0.0,
        optimizer="AdamW"
    )