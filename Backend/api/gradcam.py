# import required libraries
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

# HAM GradCAM class
class HAMGradCAM:
    def __init__(self,model,device):
        # Store trained model and device (CPU/GPU)
        self.model=model
        self.device=device

        # Freeze all layers (we don't train here, only visualize)
        for param in self.model.parameters():
            param.requires_grad = False

        # Enable gradients only for last convolution block (layer4)
        for name, param in self.model.named_parameters():
            if "layer4" in name:
                param.requires_grad = True

        # Target layer for Grad-CAM (last conv layer of ResNet50)
        self.target_layer=[self.model.layer4[-1]]

        # Image preprocessing
        self.transform=transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
        ])

        # Initialize Grad-CAM object
        self.cam=GradCAM(model=self.model,target_layers=self.target_layer)
    
    def generate_gradcam(self,image):
        # Resize image for model input
        img_resized = image.resize((224,224))

        # Convert image to tensor and add batch dimension
        img=self.transform(img_resized).unsqueeze(0).to(self.device)

        # Generate Grad-CAM heatmap
        gray_scale=self.cam(input_tensor=img)

        # Convert image to numpy for visulization
        img_np=np.array(img_resized)/255.0

        # Overlay heatmap on original image
        visulization=show_cam_on_image(img_np,gray_scale[0],use_rgb=True)

        # Return final visualization (heatmap image)
        return visulization
