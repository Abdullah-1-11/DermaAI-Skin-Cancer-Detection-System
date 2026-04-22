# import required libraries
import torch
import torch.nn as nn
from model import HAMModel
from dataloader import HAMDataLoader
import os

# HAM Train class for model training
class HAMTrain:
    def __init__(self):
        # Select device (GPU if available, else CPU)
        self.device="cuda" if torch.cuda.is_available() else "cpu"
  
        # Load training and testing data
        loader=HAMDataLoader()
        self.train_loader,self.test_loader=loader.loaders()

        # Initialize model
        model_obj=HAMModel()
        self.model=model_obj.getmodel().to(self.device)

        # Class weights (handle class imbalance in dataset)
        weights = torch.tensor([3.5, 2.5, 1.8, 5.0, 1.8, 0.3, 4.5]).to(self.device)              

        # Loss function (weighted cross entropy)
        self.loss_fn=nn.CrossEntropyLoss(weight=weights)
  
        # Optimizer 
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=0.00001
            )
        
        #  Learning rate scheduler 
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=3,
            gamma=0.5
        )

        # Track best model accuracy
        self.best_acc = 0
    

    def train(self):
        # Unfreeze only layer4 for fine-tuning
        for name, param in self.model.named_parameters():
            if "layer4" in name:
                param.requires_grad = True

        # Reinitialize optimizer after unfreezing layers
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=0.00001
            )
 
        # Training loop
        for epoch in range(50):
            self.model.train()

            total_loss=0
            correct_prediction=0
            total_images=0

            # Iterate over batches
            for image,label in self.train_loader:
                # Reset gradients
                self.optimizer.zero_grad()

                # Move data to device
                image=image.to(self.device)
                label=label.to(self.device)

                # Forward pass
                output=self.model(image)

                # Compute loss
                loss=self.loss_fn(output,label)

                # Backpropagation
                loss.backward()

                # Gradient clipping 
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
 
                # Update model weights
                self.optimizer.step()

                # Track loss
                total_loss=total_loss+loss.item()

                # Predictions
                _,index=torch.max(output,dim=1)
                prediction=index

                # Count correct predictions
                correct_prediction=correct_prediction+(prediction==label).sum().item()
                total_images=total_images+label.size(0)
 
            # Calculate average loss & accuracy
            avg_loss=total_loss/len(self.train_loader)
            train_accuracy=(correct_prediction/total_images)*100

            # Update learning rate
            self.scheduler.step()

            # Print training stats
            print("\n======================")
            print("Epoch: ",epoch+1)
            print("Loss: ",avg_loss)
            print("Train accuracy: ",train_accuracy)
 
            # Evaluate model on test set
            test_accuracy=self.test()

            # Save best model based on test accuracy
            if test_accuracy>self.best_acc:
                # Dir path
                dir_name=os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

                # Combine dir path with Models (folder)
                model_path=os.path.join(dir_name,"Models")

                # New best accuracy
                self.best_acc=test_accuracy

                # Save Model
                torch.save(self.model.state_dict(),os.path.join(model_path,"best_skin_model.pth"))
    
    def test(self):
        # Set model to evaluation mode
        self.model.eval()

        correct_prediction=0
        total_images=0

        # Disable gradient computation
        with torch.no_grad():
            for image,label in self.test_loader:
                # Move data to device
                image=image.to(self.device)
                label=label.to(self.device)

                # Forward pass
                output=self.model(image)

                # Get predictions
                _,index=torch.max(output,dim=1)
                prediction=index

                # Count correct predictions
                correct_prediction=correct_prediction+(prediction==label).sum().item()
                total_images=total_images+label.size(0)

            # Calculate test accuracy
            test_accuracy=(correct_prediction/total_images)*100  

            # Print test accuracy
            print("Test accuracy: ",test_accuracy)

            # Return test accuracy
            return test_accuracy


if __name__=="main":
    train_obj=HAMTrain()
    train_obj.train()
    train_obj.test()