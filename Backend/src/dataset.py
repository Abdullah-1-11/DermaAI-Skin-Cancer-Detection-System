# import libraries
import os
from torch.utils.data import Dataset
from PIL import Image

# HAM Dataset Class
class HAMDataset(Dataset):
    def __init__(self,data,transform=None):
        # Store dataset
        self.data=data.reset_index(drop=True)

        # Get project root directory dynamically
        dir_name=os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

        # Path to image folder (HAM10000 images)
        self.imgfolder_path=os.path.join(dir_name,"Data","images")

        # Image transformations (augmentation / normalization)
        self.transform=transform
    
    def __len__(self):
        # Total number of samples in dataset
        return len(self.data)
    
    def __getitem__(self, index):
        # Get image ID from dataframe
        image_id=self.data.loc[index,"image_id"]

        # Get corresponding label
        label=self.data.loc[index,"label"]

        # Construct full image path
        image_path=os.path.join(self.imgfolder_path,image_id + ".jpg")

        # Load image and convert to RGB format
        image=Image.open(image_path).convert("RGB")

        # Apply transformations if available
        if self.transform:
            image=self.transform(image)

        # Return image and label
        return image,label
