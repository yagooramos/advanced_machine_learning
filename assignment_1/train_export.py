import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split

from labels import MEAN, STD, LABELS


# -----------------------------------------------------------------------------
# Custom Dataset for Fashion-MNIST CSV files
# -----------------------------------------------------------------------------
class FashionMNISTCSV(Dataset):

    def __init__(self, csv_path: Path, transform=None):
        # Load the entire CSV file into memory
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
        
        self.labels = data[:, 0].astype(np.int64)
        
        self.images = data[:, 1:].reshape(-1, 28, 28)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # Normalize pixel values
        image = image / 255.0
        
        if self.transform:
            # Convert numpy array to PyTorch tensor
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
            
            # Standardize using dataset statistics (zero mean, unit variance)
            image = (image - MEAN) / STD
        else:
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        
        return image, label

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Training hyperparameters
BATCH_SIZE = 128  # Number of images processed together in each step
EPOCHS = 10       # How many times we go through the entire training set
LR = 0.001        # Learning rate 
VAL_SPLIT = 5000  # We'll use 5000 samples from training for validation
SEED = 42         # Random seed for reproducibility

# Save the trained models
MODELS_DIR = Path(__file__).parent / "models"


# -----------------------------------------------------------------------------
# Model Definition
# -----------------------------------------------------------------------------
class FashionCNN(nn.Module):

    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # Feature extraction layers - learn patterns in the images
        self.features = nn.Sequential(
            # First conv layer
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(2),  
            
            # Second conv layer
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  
        )
        
        # Classification layers - convert features to class predictions
        self.classifier = nn.Sequential(
            nn.Flatten(),  
            nn.Linear(64 * 7 * 7, 128),  
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),  # Randomly drop 25% of neurons to prevent overfitting
            nn.Linear(128, num_classes),  # Final layer: output logits for 10 classes
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# -----------------------------------------------------------------------------
# Training & Evaluation
# -----------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()  # Set model to training mode 
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Loop through all batches in the training set
    for images, labels in loader:

        images, labels = images.to(device), labels.to(device)
        
        # Reset gradients from previous iteration
        optimizer.zero_grad()
        
        # Forward pass: compute predictions
        outputs = model(images)
        
        # Calculate how wrong our predictions are
        loss = criterion(outputs, labels)
        
        # Backward pass: compute gradients
        loss.backward()
        
        # Update model weights based on gradients
        optimizer.step()

        # Track statistics for this batch
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)  # Get the class with highest score
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    # Return average loss and accuracy for the epoch
    return running_loss / total, correct / total


@torch.no_grad()  
def evaluate(model, loader, criterion, device):
    model.eval()  # Set model to evaluation mode
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Loop through all batches without updating weights
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        # Just forward pass, no backward pass needed
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Track statistics
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    # Return average loss and accuracy
    return running_loss / total, correct / total


# -----------------------------------------------------------------------------
# ONNX Export
# -----------------------------------------------------------------------------
def export_onnx(model, onnx_path: Path, device):
    model.eval()
    
    # Create a dummy input with the right shape to trace the model
    dummy_input = torch.randn(1, 1, 28, 28, device=device)
    
    # Export to ONNX format 
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],  # Name for the input tensor
        output_names=["logits"],  # Name for the output tensor
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},  # Allow variable batch size
        opset_version=17,  # ONNX operator set version
    )
    print(f"ONNX model saved to {onnx_path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train Fashion-MNIST CNN")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Look for CSV files in the same folder as this script
    data_dir = Path(__file__).parent
    train_csv = data_dir / "fashion-mnist_train.csv"
    test_csv = data_dir / "fashion-mnist_test.csv"

    # Make sure the files exist 
    if not train_csv.exists():
        print(f"ERROR: Training file not found: {train_csv}")
        return
    if not test_csv.exists():
        print(f"ERROR: Test file not found: {test_csv}")
        return

    # Load the CSV files into our custom dataset class
    print("Loading training data...")
    train_full = FashionMNISTCSV(train_csv, transform=True)
    print("Loading test data...")
    test_set = FashionMNISTCSV(test_csv, transform=True)

    # Split training data into train and validation sets
    torch.manual_seed(SEED)  # For reproducible splits
    train_size = len(train_full) - VAL_SPLIT
    train_set, val_set = random_split(train_full, [train_size, VAL_SPLIT])

    # Create data loaders 
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

    # Set up the model, loss function, and optimizer
    model = FashionCNN(num_classes=10).to(device)  
    criterion = nn.CrossEntropyLoss()  
    optimizer = optim.Adam(model.parameters(), lr=args.lr)  

    # Main training loop
    print(f"\nTraining for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        # Train on training set
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        
        # Evaluate on validation set to monitor progress
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        # Print progress for this epoch
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

    # Final evaluation on test set 
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    # Save the trained models for later use
    MODELS_DIR.mkdir(parents=True, exist_ok=True)  # Create models folder if it doesn't exist
    
    # Save PyTorch format 
    pth_path = MODELS_DIR / "fashion_cnn.pth"
    torch.save(model.state_dict(), pth_path) 
    print(f"PyTorch model saved to {pth_path}")

    # Export to ONNX format 
    onnx_path = MODELS_DIR / "fashion_cnn.onnx"
    export_onnx(model, onnx_path, device)

    print("\nDone! Model files are in the 'models/' folder.")


if __name__ == "__main__":
    main()
