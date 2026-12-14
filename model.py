import torch.nn as nn
import torchvision.models as models


class SimpleCNN(nn.Module):
    """
    3 blocs Conv+ReLU+MaxPool → chaque MaxPool divise H et W par 2
    224 → 112 → 56 → 28  (après 3 MaxPool2d(2))
    Flatten : 64 × 28 × 28 = 50 176
    """
    def __init__(self, num_classes=2):
        super().__init__()

        self.bloc1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.bloc2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.bloc3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classificateur = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.bloc1(x)
        x = self.bloc2(x)
        x = self.bloc3(x)
        x = self.classificateur(x)
        return x


def compter_parametres(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paramètres totaux      : {total:,}")
    print(f"Paramètres entraînables: {trainable:,}")
    return total, trainable


def charger_resnet(num_classes=2, pretrained=True, freeze=True):
    model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    if freeze:
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
