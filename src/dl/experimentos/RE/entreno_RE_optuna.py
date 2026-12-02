import optuna
import torch
import subprocess
import sys
import os
import pandas as pd

DATASET_DIR = "/home/userdca/jadavidr/Project/datasets/yolo_RE"
DATA_YAML = f"{DATASET_DIR}/data.yaml"
PROJECT_NAME = "YOLO_Optuna"

def objective(trial):
    # =========================================================================
    # 1. SUGERENCIA DE HIPERPARÁMETROS CON OPTUNA
    # =========================================================================
    
    # A. Optimizador y planificación de tasa de aprendizaje (Learning Rate)
    lr0 = trial.suggest_float("lr0", 1e-5, 1e-2, log=True)
    lrf = trial.suggest_float("lrf", 0.01, 0.5)  # Fracción final del lr (lr0 * lrf)
    momentum = trial.suggest_float("momentum", 0.80, 0.98)  # Beta1 en AdamW
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    warmup_epochs = trial.suggest_int("warmup_epochs", 1, 5)
    cos_lr = trial.suggest_categorical("cos_lr", [True, False])
    
    # B. Pesos de la función de pérdida (Loss Gains)
    box = trial.suggest_float("box", 5.0, 10.0)   # Peso de precisión en cajas delimitadoras
    cls = trial.suggest_float("cls", 0.3, 2.0)    # Peso de clasificación (4 estados patológicos)
    dfl = trial.suggest_float("dfl", 1.0, 2.5)    # Peso de Distribution Focal Loss
    
    # C. Aumentaciones espaciales y estructurales en línea (moderadas)
    mosaic = trial.suggest_float("mosaic", 0.0, 1.0)
    close_mosaic = trial.suggest_int("close_mosaic", 5, 15)  # Desactivar mosaic N épocas antes del final
    mixup = trial.suggest_float("mixup", 0.0, 0.3)
    scale = trial.suggest_float("scale", 0.1, 0.5)
    translate = trial.suggest_float("translate", 0.0, 0.2)

    trial_name = f"trial_{trial.number}"
    
    # =========================================================================
    # 2. SUBPROCESO AISLADO PARA DDP EN LAS 8 GPUs
    # =========================================================================
    train_code = f"""
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11m.pt")
    model.train(
        data="{DATA_YAML}",
        
        imgsz=640,
        batch=64,
        project="{PROJECT_NAME}",
        name="{trial_name}",
        exist_ok=True,
        device=[0, 1, 2, 3, 4, 5, 6, 7],
        workers=8,
        optimizer="AdamW",
        
        # Hiperparámetros del optimizador
        lr0={lr0},
        lrf={lrf},
        momentum={momentum},
        weight_decay={weight_decay},
        warmup_epochs={warmup_epochs},
        cos_lr={cos_lr},
        
        # Hiperparámetros de pérdida
        box={box},
        cls={cls},
        dfl={dfl},
        
        # Hiperparámetros de aumentación geométrica
        mosaic={mosaic},
        close_mosaic={close_mosaic},
        mixup={mixup},
        scale={scale},
        translate={translate},
        
        # Bloqueo radiométrico para proteger la firma multiespectral (RE / RGN)
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        
        verbose=False
    )
"""
    print(
        f"\n---> Iniciando {trial_name} | "
        f"lr0={lr0:.6f}, lrf={lrf:.2f}, wd={weight_decay:.6f}, "
        f"box={box:.2f}, cls={cls:.2f}, dfl={dfl:.2f}, "
        f"mosaic={mosaic:.2f}, mixup={mixup:.2f}"
    )
    
    # 3. Ejecutar el entrenamiento y esperar a que termine limpiamente
    process = subprocess.run([sys.executable, "-c", train_code])
    
    if process.returncode != 0:
        print(f"ADVERTENCIA: El {trial_name} tuvo un fallo en ejecución.")
        raise optuna.TrialPruned()
        
    # 4. Leer la mejor métrica (mAP50-95) directamente del CSV generado por Ultralytics
    csv_path = os.path.join(PROJECT_NAME, trial_name, "results.csv")
    if not os.path.exists(csv_path):
        raise optuna.TrialPruned()
        
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    
    best_map = df["metrics/mAP50-95(B)"].max()
    print(f"---> Finalizó {trial_name} | Mejor mAP50-95: {best_map:.4f}\n")
    
    return float(best_map)

if __name__ == '__main__':
    print("¿PyTorch detecta alguna GPU?:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(f"Cantidad de GPUs listas para DDP: {torch.cuda.device_count()}")
    
    # NOTA: Si ya tenías una base de datos con solo 3 parámetros, es recomendable 
    # usar un nuevo study_name o archivo .db para evitar conflictos de distribuciones.
    study = optuna.create_study(
        study_name="optimizacion_yolo_re_v2",
        storage="sqlite:///optuna_yolo_re_v2.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    
    # Al pasar de 3 a 14 hiperparámetros, se recomienda subir n_trials (ej. 30 a 50)
    study.optimize(objective, n_trials=30)
    
    print("\n==================================================")
    print("=== MEJORES HIPERPARÁMETROS ENCONTRADOS ===")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print(f"\nMejor mAP50-95 alcanzado (en 30 épocas): {study.best_value:.4f}")
    print(f"Ensayo ganador: trial_{study.best_trial.number}")
    print("==================================================")