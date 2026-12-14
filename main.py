import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision import models

from sklearn.metrics import confusion_matrix, classification_report

# ── Contrôle d'exécution ─────────────────────────────────────────────────────
# Mettre True uniquement pour les parties à exécuter.
# Les figures déjà générées ne sont PAS recalculées si le flag est False.
RUN_PARTIES_1_3 = False   # Visualisations dataset             (~rapide)
RUN_PARTIE_5    = False   # CNN simple         20 epochs       (~4 min)
RUN_PARTIE_6    = False   # CNN normalisé      20 epochs       (~4 min)
RUN_PARTIE_7    = False   # CNN augmenté       20 epochs       (~4 min)
RUN_PARTIE_8    = False   # Comparaison optimiseurs  3×20 ep   (~12 min)
RUN_PARTIE_9    = False   # LR Scheduler       2×20 epochs     (~8 min)
RUN_PARTIE_11   = False   # Transfer learning ResNet18         (~4 min)
RUN_PARTIE_12   = False  # Fine-tuning ResNet18 layer4        (~4 min)
RUN_PARTIE_13   = True    # Matrice de confusion + erreurs     (~rapide)
# ─────────────────────────────────────────────────────────────────────────────

# Config (MPS sur Apple, sinon CPU)
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Device utilisé : {device}")

# Paths — absolus, indépendants du répertoire courant du terminal
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR  = os.path.join(SCRIPT_DIR, "data", "train")
VAL_DIR    = os.path.join(SCRIPT_DIR, "data", "test")
CKPT_PATH  = os.path.join(SCRIPT_DIR, "melanoma_resnet18.pth")

OUT_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

def fig_path(nom):
    return os.path.join(OUT_DIR, nom)

# Constantes partagées (rapides à calculer, toujours disponibles)
from dataset import MelonaDataset
from transforms import transform_base
from model import SimpleCNN, compter_parametres
from train import train_one_epoch, evaluate

classes     = sorted(d for d in os.listdir(TRAIN_DIR) if not d.startswith("."))  # skip .DS_Store
num_classes = len(classes)
BATCH_SIZE  = 32
NUM_EPOCHS  = 20

# MEAN/STD calculées sur le train set (Partie 6) — valeurs par défaut hardcodées
# Si RUN_PARTIE_6 = True, elles seront recalculées et mises à jour.
MEAN_CALC = [0.723, 0.556, 0.539]
STD_CALC  = [0.214, 0.204, 0.218]

# DataLoaders de base (toujours créés, utilisés par Parties 5 et comparaisons)
train_dataset = MelonaDataset(TRAIN_DIR, transform=transform_base)
val_dataset   = MelonaDataset(VAL_DIR,   transform=transform_base)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Historiques vides par défaut (remplis si les parties correspondantes tournent)
history      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
history_norm = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
history_aug  = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

# Fonction utilitaire commune
def tracer_courbes(history, titre, save_name):
    epochs = range(1, len(history["train_loss"]) + 1)
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train",      color="steelblue")
    ax1.plot(epochs, history["val_loss"],   label="Validation", color="tomato")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"Loss — {titre}"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train",      color="steelblue")
    ax2.plot(epochs, history["val_acc"],   label="Validation", color="tomato")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Accuracy — {titre}"); ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(fig_path(save_name), dpi=150)
    plt.show()
    print(f"Figure sauvegardée : {save_name}")


# ==================================================
# PARTIES 1–3 – Explorer le dataset / DataLoader
# ==================================================
if RUN_PARTIES_1_3:
    print(f"\nNombre de classes : {num_classes}")
    print(f"Classes : {classes}")

    counts = {}
    for classe in classes:
        chemin_classe = os.path.join(TRAIN_DIR, classe)
        nb_images = len([f for f in os.listdir(chemin_classe) if f.endswith(".jpg")])
        counts[classe] = nb_images
        print(f"  {classe} : {nb_images} images")

    # Exemples d'images
    NB_PAR_CLASSE = 3
    fig, axes = plt.subplots(num_classes, NB_PAR_CLASSE, figsize=(NB_PAR_CLASSE * 3, num_classes * 3))
    axes = axes.flatten()
    idx = 0
    for classe in classes:
        chemin_classe = os.path.join(TRAIN_DIR, classe)
        fichiers = sorted([f for f in os.listdir(chemin_classe) if f.endswith(".jpg")])
        for fichier in fichiers[:NB_PAR_CLASSE]:
            img = Image.open(os.path.join(chemin_classe, fichier)).convert("RGB")
            axes[idx].imshow(img); axes[idx].set_title(classe, fontsize=10); axes[idx].axis("off")
            idx += 1
    plt.suptitle("Exemples du dataset Melanoma (train)", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_path("partie1_exemples.png"), dpi=150); plt.show()

    # Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.keys(), counts.values(), color=["steelblue", "tomato"])
    ax.set_xlabel("Classe"); ax.set_ylabel("Nombre d'images")
    ax.set_title("Distribution des classes – train set")
    for classe, nb in counts.items():
        ax.text(classe, nb + 50, str(nb), ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(fig_path("partie1_distribution.png"), dpi=150); plt.show()

    # Partie 2 — Tenseur
    to_tensor = transforms.ToTensor()
    chemin_exemple = os.path.join(
        TRAIN_DIR, "Benign",
        sorted([f for f in os.listdir(os.path.join(TRAIN_DIR, "Benign")) if f.endswith(".jpg")])[0]
    )
    img_pil    = Image.open(chemin_exemple).convert("RGB")
    img_tensor = to_tensor(img_pil)
    print(f"\n--- Partie 2 ---")
    print(f"Taille originale (PIL) : {img_pil.size}")
    print(f"Forme du tenseur : {img_tensor.shape}")
    print(f"Valeurs : min={img_tensor.min():.4f}  max={img_tensor.max():.4f}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes = axes.flatten()
    img_numpy = img_tensor.permute(1, 2, 0).numpy()
    axes[0].imshow(img_numpy); axes[0].set_title(f"Original\n{list(img_tensor.shape)}", fontsize=9); axes[0].axis("off")
    for i, (nom, cmap) in enumerate(zip(["Rouge", "Vert", "Bleu"], ["Reds", "Greens", "Blues"])):
        canal = img_tensor[i].numpy()
        axes[i+1].imshow(canal, cmap=cmap)
        axes[i+1].set_title(f"Canal {nom}\nmin={canal.min():.2f}  max={canal.max():.2f}", fontsize=9)
        axes[i+1].axis("off")
    plt.suptitle(f"Tenseur PyTorch — forme {list(img_tensor.shape)}", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_path("partie2_canaux_rgb.png"), dpi=150); plt.show()

    # Partie 3 — Visualiser un batch
    print(f"\n--- Partie 3 : Dataset et DataLoader ---")
    print(f"Train set : {len(train_dataset)} images  |  Val set : {len(val_dataset)} images")
    print(f"Classes : {train_dataset.classes}  |  Mapping : {train_dataset.class_to_idx}")
    images_batch, labels_batch = next(iter(train_loader))
    print(f"Forme batch images : {images_batch.shape}  |  labels : {labels_batch.shape}")

    NB_AFFICH = 8
    fig, axes = plt.subplots(2, NB_AFFICH // 2, figsize=(16, 8))
    axes = axes.flatten()
    for i in range(NB_AFFICH):
        img = images_batch[i].permute(1, 2, 0).numpy().clip(0, 1)
        axes[i].imshow(img); axes[i].set_title(train_dataset.classes[labels_batch[i].item()], fontsize=10); axes[i].axis("off")
    plt.suptitle(f"Batch train — {NB_AFFICH} images (batch_size={BATCH_SIZE})", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_path("partie3_batch_train.png"), dpi=150); plt.show()
    print("Figures sauvegardées : partie1/2/3")


# ==================================================
# PARTIE 5 – Construire et entraîner un premier CNN
# ==================================================
if RUN_PARTIE_5:
    model = SimpleCNN(num_classes=num_classes).to(device)
    print("\n--- Partie 5 : SimpleCNN ---")
    compter_parametres(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print(f"Entraînement CNN simple ({NUM_EPOCHS} epochs) ...")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, device)
        duree = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | "
              f"Loss train {train_loss:.4f}  val {val_loss:.4f} | "
              f"Acc train {train_acc:.3f}  val {val_acc:.3f} | "
              f"{duree:.1f}s")

    tracer_courbes(history, titre="CNN simple", save_name="partie5_courbes_cnn_simple.png")


# ==================================================
# PARTIE 6 – Normalisation
# ==================================================
if RUN_PARTIE_6:
    print("\n--- Partie 6 : calcul MEAN/STD sur le train set ---")
    stat_loader = DataLoader(
        MelonaDataset(TRAIN_DIR, transform=transform_base),
        batch_size=64, shuffle=False, num_workers=0
    )
    mean = torch.zeros(3)
    std  = torch.zeros(3)
    n_pixels = 0
    for imgs, _ in stat_loader:
        b, c, h, w = imgs.shape
        n_pixels += b * h * w
        mean += imgs.sum(dim=[0, 2, 3])
        std  += (imgs ** 2).sum(dim=[0, 2, 3])
    mean /= n_pixels
    std   = (std / n_pixels - mean ** 2).sqrt()
    MEAN_CALC = mean.tolist()
    STD_CALC  = std.tolist()
    print(f"MEAN calculée : {[round(v, 4) for v in MEAN_CALC]}")
    print(f"STD  calculée : {[round(v, 4) for v in STD_CALC]}")

    transform_normalise_reel = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN_CALC, std=STD_CALC),
    ])
    train_dataset_norm = MelonaDataset(TRAIN_DIR, transform=transform_normalise_reel)
    val_dataset_norm   = MelonaDataset(VAL_DIR,   transform=transform_normalise_reel)
    train_loader_norm  = DataLoader(train_dataset_norm, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader_norm    = DataLoader(val_dataset_norm,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model_norm     = SimpleCNN(num_classes=num_classes).to(device)
    criterion_norm = nn.CrossEntropyLoss()
    optimizer_norm = optim.Adam(model_norm.parameters(), lr=1e-3)

    print(f"Entraînement CNN normalisé ({NUM_EPOCHS} epochs) ...")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model_norm, train_loader_norm, criterion_norm, optimizer_norm, device)
        vl_loss, vl_acc = evaluate(model_norm, val_loader_norm, criterion_norm, device)
        duree = time.time() - t0
        history_norm["train_loss"].append(tr_loss)
        history_norm["val_loss"].append(vl_loss)
        history_norm["train_acc"].append(tr_acc)
        history_norm["val_acc"].append(vl_acc)
        print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | "
              f"Loss train {tr_loss:.4f}  val {vl_loss:.4f} | "
              f"Acc train {tr_acc:.3f}  val {vl_acc:.3f} | "
              f"{duree:.1f}s")

    tracer_courbes(history_norm, titre="CNN normalisé", save_name="partie6_courbes_normalise.png")

    if history["train_loss"]:
        epochs = range(1, NUM_EPOCHS + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(epochs, history["val_loss"],      label="Sans normalisation", color="steelblue", linestyle="--")
        ax1.plot(epochs, history_norm["val_loss"], label="Avec normalisation", color="tomato")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Val Loss")
        ax1.set_title("Comparaison Val Loss"); ax1.legend(); ax1.grid(alpha=0.3)
        ax2.plot(epochs, history["val_acc"],      label="Sans normalisation", color="steelblue", linestyle="--")
        ax2.plot(epochs, history_norm["val_acc"], label="Avec normalisation", color="tomato")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val Accuracy")
        ax2.set_title("Comparaison Val Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
        ax2.set_ylim(0, 1)
        plt.suptitle("Partie 6 — Impact de la normalisation", fontsize=13)
        plt.tight_layout()
        plt.savefig(fig_path("partie6_comparaison.png"), dpi=150); plt.show()
        print("Figure sauvegardée : partie6_comparaison.png")


# ==================================================
# PARTIE 7 – Data Augmentation
# ==================================================
if RUN_PARTIE_7:
    print("\n--- Partie 7 : Data Augmentation ---")

    train_transform_aug = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN_CALC, std=STD_CALC),
    ])
    val_transform_aug = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN_CALC, std=STD_CALC),
    ])

    train_dataset_aug = MelonaDataset(TRAIN_DIR, transform=train_transform_aug)
    val_dataset_aug   = MelonaDataset(VAL_DIR,   transform=val_transform_aug)
    train_loader_aug  = DataLoader(train_dataset_aug, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader_aug    = DataLoader(val_dataset_aug,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model_aug     = SimpleCNN(num_classes=num_classes).to(device)
    criterion_aug = nn.CrossEntropyLoss()
    optimizer_aug = optim.Adam(model_aug.parameters(), lr=1e-3)

    print(f"Entraînement CNN augmenté ({NUM_EPOCHS} epochs) ...")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model_aug, train_loader_aug, criterion_aug, optimizer_aug, device)
        vl_loss, vl_acc = evaluate(model_aug, val_loader_aug, criterion_aug, device)
        duree = time.time() - t0
        history_aug["train_loss"].append(tr_loss)
        history_aug["val_loss"].append(vl_loss)
        history_aug["train_acc"].append(tr_acc)
        history_aug["val_acc"].append(vl_acc)
        print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | "
              f"Loss train {tr_loss:.4f}  val {vl_loss:.4f} | "
              f"Acc train {tr_acc:.3f}  val {vl_acc:.3f} | "
              f"{duree:.1f}s")

    tracer_courbes(history_aug, titre="CNN augmenté", save_name="partie7_courbes_augmente.png")

    if history_norm["train_loss"]:
        epochs = range(1, NUM_EPOCHS + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(epochs, history_norm["val_loss"], label="Normalisé (P6)", color="steelblue", linestyle="--")
        ax1.plot(epochs, history_aug["val_loss"],  label="Augmenté (P7)",  color="tomato")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Val Loss")
        ax1.set_title("Comparaison Val Loss"); ax1.legend(); ax1.grid(alpha=0.3)
        ax2.plot(epochs, history_norm["val_acc"], label="Normalisé (P6)", color="steelblue", linestyle="--")
        ax2.plot(epochs, history_aug["val_acc"],  label="Augmenté (P7)",  color="tomato")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val Accuracy")
        ax2.set_title("Comparaison Val Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)
        ax2.set_ylim(0, 1)
        plt.suptitle("Partie 7 — Impact de l'augmentation de données", fontsize=13)
        plt.tight_layout()
        plt.savefig(fig_path("partie7_comparaison.png"), dpi=150); plt.show()
        print("Figure sauvegardée : partie7_comparaison.png")


# ==================================================
# PARTIE 8 – Comparaison des optimiseurs
# ==================================================
if RUN_PARTIE_8:
    print("\n--- Partie 8 : Comparaison des optimiseurs ---")

    # Pipeline normalisé (MEAN/STD hardcodés ou calculés en P6)
    transform_norm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN_CALC, std=STD_CALC),
    ])
    train_ds_p8 = MelonaDataset(TRAIN_DIR, transform=transform_norm)
    val_ds_p8   = MelonaDataset(VAL_DIR,   transform=transform_norm)
    train_ld_p8 = DataLoader(train_ds_p8, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ld_p8   = DataLoader(val_ds_p8,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    configs = [
        ("Adam lr=1e-3", optim.Adam,   {"lr": 1e-3}),
        ("Adam lr=1e-4", optim.Adam,   {"lr": 1e-4}),
        ("SGD lr=1e-2",  optim.SGD,    {"lr": 1e-2, "momentum": 0.9}),
    ]
    couleurs = ["steelblue", "tomato", "seagreen"]

    histories_p8 = {}

    for (nom, OptClass, opt_kwargs), couleur in zip(configs, couleurs):
        print(f"\n  [{nom}]")
        m   = SimpleCNN(num_classes=num_classes).to(device)
        crit = nn.CrossEntropyLoss()
        opt  = OptClass(m.parameters(), **opt_kwargs)
        hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        for epoch in range(1, NUM_EPOCHS + 1):
            t0 = time.time()
            tl, ta = train_one_epoch(m, train_ld_p8, crit, opt, device)
            vl, va = evaluate(m, val_ld_p8, crit, device)
            duree  = time.time() - t0
            hist["train_loss"].append(tl)
            hist["val_loss"].append(vl)
            hist["train_acc"].append(ta)
            hist["val_acc"].append(va)
            print(f"  Epoch {epoch:2d}/{NUM_EPOCHS} | "
                  f"Loss train {tl:.4f}  val {vl:.4f} | "
                  f"Acc train {ta:.3f}  val {va:.3f} | "
                  f"{duree:.1f}s")

        histories_p8[nom] = hist

    # Courbes comparatives
    epochs = range(1, NUM_EPOCHS + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for (nom, _, __), couleur in zip(configs, couleurs):
        h = histories_p8[nom]
        axes[0, 0].plot(epochs, h["train_loss"], label=nom, color=couleur)
        axes[0, 1].plot(epochs, h["val_loss"],   label=nom, color=couleur)
        axes[1, 0].plot(epochs, h["train_acc"],  label=nom, color=couleur)
        axes[1, 1].plot(epochs, h["val_acc"],    label=nom, color=couleur)

    titres = ["Train Loss", "Val Loss", "Train Accuracy", "Val Accuracy"]
    for ax, titre in zip(axes.flatten(), titres):
        ax.set_xlabel("Epoch"); ax.set_title(titre); ax.legend(); ax.grid(alpha=0.3)
        if "Accuracy" in titre:
            ax.set_ylim(0, 1)

    plt.suptitle("Partie 8 — Comparaison des optimiseurs", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_path("partie8_comparaison_optimiseurs.png"), dpi=150)
    plt.show()
    print("Figure sauvegardée : partie8_comparaison_optimiseurs.png")


# ==================================================
# PARTIE 9 – LR Scheduler
# ==================================================
if RUN_PARTIE_9:
    print("\n--- Partie 9 : LR Scheduler (StepLR) ---")

    transform_norm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN_CALC, std=STD_CALC),
    ])
    train_ds_p9 = MelonaDataset(TRAIN_DIR, transform=transform_norm)
    val_ds_p9   = MelonaDataset(VAL_DIR,   transform=transform_norm)
    train_ld_p9 = DataLoader(train_ds_p9, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ld_p9   = DataLoader(val_ds_p9,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    def entrainer_avec_scheduler(use_scheduler, label):
        m    = SimpleCNN(num_classes=num_classes).to(device)
        crit = nn.CrossEntropyLoss()
        opt  = optim.Adam(m.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1) if use_scheduler else None

        hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
        print(f"\n  [{label}]")

        for epoch in range(1, NUM_EPOCHS + 1):
            current_lr = opt.param_groups[0]["lr"]
            hist["lr"].append(current_lr)

            t0 = time.time()
            tl, ta = train_one_epoch(m, train_ld_p9, crit, opt, device)
            vl, va = evaluate(m, val_ld_p9, crit, device)
            duree  = time.time() - t0

            if scheduler:
                scheduler.step()

            hist["train_loss"].append(tl)
            hist["val_loss"].append(vl)
            hist["train_acc"].append(ta)
            hist["val_acc"].append(va)

            print(f"  Epoch {epoch:2d}/{NUM_EPOCHS} | lr={current_lr:.0e} | "
                  f"Loss train {tl:.4f}  val {vl:.4f} | "
                  f"Acc train {ta:.3f}  val {va:.3f} | "
                  f"{duree:.1f}s")
        return hist

    hist_sans = entrainer_avec_scheduler(use_scheduler=False, label="Adam lr=1e-3 sans scheduler")
    hist_avec = entrainer_avec_scheduler(use_scheduler=True,  label="Adam lr=1e-3 + StepLR(step=7, gamma=0.1)")

    # Courbes comparatives
    epochs = range(1, NUM_EPOCHS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, hist_sans["val_loss"], label="Sans scheduler", color="steelblue", linestyle="--")
    axes[0].plot(epochs, hist_avec["val_loss"], label="Avec StepLR",    color="tomato")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Val Loss")
    axes[0].set_title("Val Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, hist_sans["val_acc"], label="Sans scheduler", color="steelblue", linestyle="--")
    axes[1].plot(epochs, hist_avec["val_acc"], label="Avec StepLR",    color="tomato")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val Accuracy")
    axes[1].set_title("Val Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0, 1)

    axes[2].plot(epochs, hist_avec["lr"], color="tomato", marker="o", markersize=4)
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Learning Rate")
    axes[2].set_title("Évolution du LR (avec StepLR)")
    axes[2].set_yscale("log"); axes[2].grid(alpha=0.3)

    plt.suptitle("Partie 9 — LR Scheduler (StepLR step=7 gamma=0.1)", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_path("partie9_lr_scheduler.png"), dpi=150)
    plt.show()
    print("Figure sauvegardée : partie9_lr_scheduler.png")


# ==================================================
# PARTIE 11 – Transfer Learning ResNet18 (backbone gelé)
# ==================================================
if RUN_PARTIE_11:
    from model import charger_resnet

    print("\n--- Partie 11 : Transfer Learning ResNet18 ---")

    # Normalisation ImageNet — OBLIGATOIRE car les filtres ResNet ont été appris avec ces stats
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]

    transform_imagenet = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds_p11 = MelonaDataset(TRAIN_DIR, transform=transform_imagenet)
    val_ds_p11   = MelonaDataset(VAL_DIR,   transform=transform_imagenet)
    train_ld_p11 = DataLoader(train_ds_p11, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ld_p11   = DataLoader(val_ds_p11,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Backbone gelé : seule la couche fc s'entraîne
    resnet_gele = charger_resnet(num_classes=num_classes, pretrained=True, freeze=True).to(device)

    print("\nParamètres ResNet18 backbone gelé :")
    compter_parametres(resnet_gele)

    criterion_p11 = nn.CrossEntropyLoss()
    optimizer_p11 = optim.Adam(resnet_gele.parameters(), lr=1e-3)

    history_resnet = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\nEntraînement ResNet18 backbone gelé ({NUM_EPOCHS} epochs) ...")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(resnet_gele, train_ld_p11, criterion_p11, optimizer_p11, device)
        vl, va = evaluate(resnet_gele, val_ld_p11, criterion_p11, device)
        duree  = time.time() - t0
        history_resnet["train_loss"].append(tl)
        history_resnet["val_loss"].append(vl)
        history_resnet["train_acc"].append(ta)
        history_resnet["val_acc"].append(va)
        print(f"  Epoch {epoch:2d}/{NUM_EPOCHS} | "
              f"Loss train {tl:.4f}  val {vl:.4f} | "
              f"Acc train {ta:.3f}  val {va:.3f} | "
              f"{duree:.1f}s")

    tracer_courbes(history_resnet, titre="ResNet18 backbone gelé", save_name="partie11_resnet_gele.png")

    # Résumé comparatif (valeurs de référence issues des parties précédentes)
    print("\n── Comparaison résumée ──────────────────────────────────")
    print(f"  SimpleCNN from scratch (P5) : val_acc ~91-93%  | paramètres entraînables : 12 869 410")
    print(f"  CNN normalisé         (P6) : val_acc ~94%     | paramètres entraînables : 12 869 410")
    total, trainable = compter_parametres(resnet_gele)
    print(f"  ResNet18 backbone gelé(P11): val_acc {history_resnet['val_acc'][-1]:.1%} | "
          f"paramètres entraînables : {trainable:,}")
    print("─────────────────────────────────────────────────────────")


# ==================================================
# PARTIE 12 – Fine-tuning ResNet18 (layer4 dégelé)
# ==================================================
if RUN_PARTIE_12:
    from model import charger_resnet

    print("\n--- Partie 12 : Fine-tuning ResNet18 (layer4 dégelé) ---")

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]

    transform_imagenet = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds_p12 = MelonaDataset(TRAIN_DIR, transform=transform_imagenet)
    val_ds_p12   = MelonaDataset(VAL_DIR,   transform=transform_imagenet)
    train_ld_p12 = DataLoader(train_ds_p12, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ld_p12   = DataLoader(val_ds_p12,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Charger ResNet18 avec backbone gelé, puis dégeler layer4 uniquement
    resnet_ft = charger_resnet(num_classes=num_classes, pretrained=True, freeze=True).to(device)
    for param in resnet_ft.layer4.parameters():
        param.requires_grad = True

    print("\nParamètres ResNet18 fine-tuning (layer4 + fc) :")
    compter_parametres(resnet_ft)

    # LR différencié : layer4 s'adapte doucement, fc apprend vite
    optimizer_ft = optim.Adam([
        {"params": resnet_ft.layer4.parameters(), "lr": 1e-4},
        {"params": resnet_ft.fc.parameters(),     "lr": 1e-3},
    ])
    criterion_ft = nn.CrossEntropyLoss()

    history_ft = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_ckpt    = CKPT_PATH

    print(f"\nEntraînement fine-tuning ({NUM_EPOCHS} epochs) ...")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(resnet_ft, train_ld_p12, criterion_ft, optimizer_ft, device)
        vl, va = evaluate(resnet_ft, val_ld_p12, criterion_ft, device)
        duree  = time.time() - t0
        history_ft["train_loss"].append(tl)
        history_ft["val_loss"].append(vl)
        history_ft["train_acc"].append(ta)
        history_ft["val_acc"].append(va)
        if va > best_val_acc:
            best_val_acc = va
            torch.save(resnet_ft.state_dict(), best_ckpt)
        print(f"  Epoch {epoch:2d}/{NUM_EPOCHS} | "
              f"Loss train {tl:.4f}  val {vl:.4f} | "
              f"Acc train {ta:.3f}  val {va:.3f} | "
              f"{duree:.1f}s  {'← best' if va == best_val_acc else ''}")

    print(f"\nMeilleur modèle sauvegardé : melanoma_resnet18.pth (val_acc={best_val_acc:.3f})")
    tracer_courbes(history_ft, titre="ResNet18 fine-tuning (layer4)", save_name="partie12_resnet_finetune.png")

    print("\n── Comparaison P11 vs P12 ───────────────────────────────")
    print(f"  ResNet18 backbone gelé  (P11) : val_acc ~90%   | params entraînables :     1 026")
    _, trainable_ft = compter_parametres(resnet_ft)
    print(f"  ResNet18 fine-tuning    (P12) : val_acc {history_ft['val_acc'][-1]:.1%}  | "
          f"params entraînables : {trainable_ft:,}")
    print("─────────────────────────────────────────────────────────")


# ==================================================
# PARTIE 13 – Matrice de confusion + analyse des erreurs
# ==================================================
if RUN_PARTIE_13:
    from model import charger_resnet
    from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

    print("\n--- Partie 13 : Matrice de confusion + analyse des erreurs ---")

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]

    best_ckpt = CKPT_PATH
    if not os.path.exists(best_ckpt):
        print(f"ERREUR : fichier {best_ckpt} introuvable.")
        print("Lance d'abord RUN_PARTIE_12 = True pour générer le checkpoint.")
    else:
        # Charger le meilleur modèle
        resnet_eval = charger_resnet(num_classes=num_classes, pretrained=False, freeze=False).to(device)
        for param in resnet_eval.layer4.parameters():
            param.requires_grad = True
        resnet_eval.load_state_dict(torch.load(best_ckpt, map_location=device))
        resnet_eval.eval()
        print(f"Modèle chargé : {best_ckpt}")

        # DataLoader normalisé pour les prédictions
        transform_eval = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        # DataLoader sans normalisation pour l'affichage des images
        transform_display = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        val_ds_eval    = MelonaDataset(VAL_DIR, transform=transform_eval)
        val_ds_display = MelonaDataset(VAL_DIR, transform=transform_display)
        val_ld_eval    = DataLoader(val_ds_eval, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        class_names = val_ds_eval.classes  # ['Benign', 'Malignant']

        # Collecter toutes les prédictions
        all_preds  = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in val_ld_eval:
                imgs = imgs.to(device)
                outputs = resnet_eval(imgs)
                preds = outputs.argmax(1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.tolist())

        all_preds  = np.array(all_preds)
        all_labels = np.array(all_labels)

        # Matrice de confusion
        cm = confusion_matrix(all_labels, all_preds)
        print("\nMatrice de confusion :")
        print(f"  {'':12s}  Prédit Benign  Prédit Malignant")
        print(f"  Réel Benign    {cm[0,0]:>13d}  {cm[0,1]:>16d}")
        print(f"  Réel Malignant {cm[1,0]:>13d}  {cm[1,1]:>16d}")

        # Rapport détaillé
        print("\nRapport de classification :")
        print(classification_report(all_labels, all_preds, target_names=class_names))

        # Figure matrice de confusion
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Matrice de confusion — ResNet18 fine-tuné (meilleure epoch)")
        plt.tight_layout()
        plt.savefig(fig_path("partie13_confusion.png"), dpi=150)
        plt.show()
        print("Figure sauvegardée : partie13_confusion.png")

        # Indices des erreurs
        fn_idx = np.where((all_labels == 1) & (all_preds == 0))[0]  # Malignant → Benign (dangereux)
        fp_idx = np.where((all_labels == 0) & (all_preds == 1))[0]  # Benign → Malignant

        print(f"\nFaux négatifs (Malignant → Benign) : {len(fn_idx)} cas")
        print(f"Faux positifs (Benign → Malignant)  : {len(fp_idx)} cas")

        # Afficher des exemples d'erreurs
        NB_ERR = 4
        fig, axes = plt.subplots(2, NB_ERR, figsize=(NB_ERR * 3, 7))

        for col, idx in enumerate(fn_idx[:NB_ERR]):
            img, _ = val_ds_display[idx]
            axes[0, col].imshow(img.permute(1, 2, 0).numpy().clip(0, 1))
            axes[0, col].set_title("Malignant\n→ prédit Benign", fontsize=9, color="red")
            axes[0, col].axis("off")

        for col, idx in enumerate(fp_idx[:NB_ERR]):
            img, _ = val_ds_display[idx]
            axes[1, col].imshow(img.permute(1, 2, 0).numpy().clip(0, 1))
            axes[1, col].set_title("Benign\n→ prédit Malignant", fontsize=9, color="orange")
            axes[1, col].axis("off")

        axes[0, 0].set_ylabel("Faux négatifs\n(dangereux)", fontsize=10, color="red")
        axes[1, 0].set_ylabel("Faux positifs", fontsize=10, color="orange")

        plt.suptitle("Partie 13 — Exemples d'erreurs du modèle", fontsize=12)
        plt.tight_layout()
        plt.savefig(fig_path("partie13_erreurs.png"), dpi=150)
        plt.show()
        print("Figure sauvegardée : partie13_erreurs.png")
