# import required libraries
import torch
import torch.nn as nn
import torchvision.models as models

# HAM Model class
class HAMModel:
    def __init__(self):
        # Automatically select GPU if available, otherwise CPU
        self.device="cuda" if torch.cuda.is_available() else "cpu"

    def getmodel(self):
        # Load pretrained ResNet50 model
        model=models.resnet50(weights="IMAGENET1K_V1").to(self.device)
        
        # Freeze all pretrained layers to retain learned features
        for para in model.parameters():
            para.requires_grad=False

        # Replace final classification layer for 7 skin disease classes
        model.fc=nn.Sequential(
            nn.Linear(2048,512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256,128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128,7)
        ).to(self.device)

        # Return final model for training
        return model
        