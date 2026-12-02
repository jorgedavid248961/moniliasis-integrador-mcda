import torch
from ultralytics import YOLO

# Rutas y parámetros...
DATASET_DIR = "/home/userdca/jadavidr/Project/datasets/yolo_RE"
DATA_YAML = f"{DATASET_DIR}/data.yaml"

if __name__ == '__main__':
    # Verificación de GPUs dentro del bloque principal
    print("¿PyTorch detecta alguna GPU?:", torch.cuda.is_available())
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"Cantidad de GPUs detectadas: {num_gpus}")
        for i in range(num_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("ADVERTENCIA: PyTorch no detecta la GPU. Se usará la CPU.")

    model = YOLO("yolo11x.pt")
    
    results = model.train(
        # --- Configuración base ---
        data=DATA_YAML,
        imgsz=640,
        batch=48,                        # Bajar a 32 o 48 si da CUDA Out of Memory
        project="YOLO_Training",         
        name="entrenamiento_yolo11x",
        device=[0, 1, 2, 3, 4, 5, 6, 7], 
        workers=8,                       
        
        # --- Optimizador y Learning Rates (Optuna Trial 9) ---
        optimizer="AdamW",
        cos_lr=True,                     # Activado en el Trial 9 de Optuna
        lr0=9.324140221663475e-05,
        lrf=0.2642074046542494,
        momentum=0.926543412601132,
        weight_decay=2.847858516856295e-05,
        warmup_epochs=5,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # --- Ponderación de Pérdidas (Optuna Trial 9) ---
        box=7.4862425294619275,
        cls=0.8114931266885084,
        dfl=1.4272607415662013,
        
        # --- Aumentación de Datos (Optuna Trial 9) ---
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0.0,
        translate=0.05572929284732229,
        scale=0.12059150049999574,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        bgr=0.0,
        copy_paste=0.0,
        erasing=0.4,
        
        # --- Modificaciones manuales solicitadas ---
        epochs=700,                      # Cambia a 10 solo si es prueba de VRAM
        patience=0,                      # 0 desactiva el Early Stopping
        mosaic=0.0,                      # Sin mosaico
        mixup=0.0                        # Sin mixup
    )