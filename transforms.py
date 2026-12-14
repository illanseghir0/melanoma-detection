import torchvision.transforms as T

# Calculées sur le dataset d'entraînement (à remplir après la Partie 6)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Partie 3 : pipeline de base (resize + tensor)
transform_base = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
])

# Partie 6 : ajout de la normalisation
transform_normalise = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])

# Partie 7 : augmentation pour l'entraînement
train_transform_aug = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])

# Partie 7 : pas d'augmentation pour la validation
val_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])
