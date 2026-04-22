# import libraries
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from transform import train_transform,test_transform
from dataset import HAMDataset
from torch.utils.data import DataLoader

# HAM Data Loader Class
class HAMDataLoader:
    def __init__(self):
        # Get project root directory dynamically
        dir_name=os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        # Load metadata CSV file (HAM10000 dataset info)
        csv_path=os.path.join(dir_name,"Data","HAM10000_metadata.csv")
        # Read csv
        data=pd.read_csv(csv_path)

        # Map skin disease labels to numeric values
        label_map={
            "akiec":0,
            "bcc":1,
            "bkl":2,
            "df":3,
            "mel":4,
            "nv":5,
            "vasc":6
            }
        
        # Convert string labels into integer classes
        data["label"]=data["dx"].map(label_map)

        # Keep only required columns (image_id + label)
        data=data[["image_id","label"]]

        # Split dataset into training and testing sets (80/20 split)
        self.train_data,self.test_data=train_test_split(data,test_size=0.2,random_state=42,stratify=data["label"])

    def loaders(self):
        #  Create training dataset with augmentation transforms
        train_data=HAMDataset(self.train_data,transform=train_transform())

        # Create test dataset with clean transforms (no augmentation)
        test_data=HAMDataset(self.test_data,transform=test_transform())
        
        # Create DataLoader for batching training data
        train_loader=DataLoader(train_data,batch_size=32,shuffle=True)

        # Create DataLoader for evaluation
        test_loader=DataLoader(test_data,batch_size=32,shuffle=False)

        #  Return both loaders for training pipeline
        return train_loader,test_loader