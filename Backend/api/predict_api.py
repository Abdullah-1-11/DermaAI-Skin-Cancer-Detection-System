# import required libraries
import torch
import os
import torch.nn as nn
from torchvision import models,transforms
from gradcam import HAMGradCAM
import base64
import cv2

# Prediction class
class Prediction:
    def __init__(self):
        # Select device (GPU if available, else CPU)
        self.device="cuda" if torch.cuda.is_available() else "cpu"

        # Load base ResNet50 model (same architecture as training)
        self.model=models.resnet50(weights="IMAGENET1K_V1").to(self.device)

        # Replace final classification layer
        self.model.fc=nn.Sequential(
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

        # Load trained model weights
        base_dir=os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        model_path=os.path.join(base_dir,"Models","best_skin_model.pth")
        self.model.load_state_dict(torch.load(model_path,map_location=self.device))

        # Image preprocessing (same as training)
        self.transform=transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
        ])

        # Initialize Grad-CAM for explainability
        self.gradcam=HAMGradCAM(self.model,self.device)
    
    def predict(self,image):
        # Set model to evaluation mode
        self.model.eval()

        # Generate Grad-CAM visualization
        cam_img=self.gradcam.generate_gradcam(image)

        # Convert Grad-CAM image to base64 (for frontend display)
        _, buffer = cv2.imencode('.jpg', cam_img)
        cam_base64 = base64.b64encode(buffer).decode('utf-8')

        # Preprocess input image
        image=self.transform(image)
        image=image.unsqueeze(0).to(self.device)

        # Disable gradients
        with torch.no_grad():
            # Forward pass
            output=self.model(image)

            # Convert logits → probabilities
            probs = torch.nn.functional.softmax(output, dim=1)

            # Get highest probability class
            confidence,index=torch.max(probs,dim=1)

        # Class labels
        classes = [
                "Actinic Keratoses (akiec)",
                "Basal Cell Carcinoma (bcc)",
                "Benign Keratosis (bkl)",
                "Dermatofibroma (df)",
                "Melanoma (mel)",
                "Melanocytic Nevi (nv)",
                "Vascular Lesions (vasc)"
            ]
        
        # Return prediction result
        return {"label":classes[index.item()],
                "confidence":round(confidence.item()*100,2),
                "gradcam":cam_base64
                }

