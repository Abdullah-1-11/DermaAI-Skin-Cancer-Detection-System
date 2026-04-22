import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from model import HAMModel
from dataloader import HAMDataLoader
import os

class HAMEvaluate:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load data
        loader = HAMDataLoader()
        _, self.test_loader = loader.loaders()

        # Load model
        model_obj = HAMModel()
        self.model = model_obj.getmodel().to(self.device)

        base_dir = "/content/drive/MyDrive/DermaAI_Skin_Cancer_Detection_System"
        model_path = os.path.join(base_dir, "Models", "best_skin_model.pth")
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()

    def evaluate(self):
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Convert to numpy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        class_names = ['akiec','bcc','bkl','df','mel','nv','vasc']

        print("\n Classification Report:\n")
        print(classification_report(all_labels, all_preds, target_names=class_names))
        
        print("\n Confusion Matrix:\n")
        print(confusion_matrix(all_labels, all_preds))

        with open("report.txt","w") as f:
            f.write(classification_report(all_labels, all_preds, target_names=class_names))
if __name__ == "__main__":
    evaluator = HAMEvaluate()
    evaluator.evaluate()