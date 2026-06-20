from utils.dataset import DeepfakeDataset
from utils.preprocess import train_transforms
from torch.utils.data import DataLoader

dataset = DeepfakeDataset('data/real', 'data/fake', transform=train_transforms)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

images, labels = next(iter(loader))
print(f"Dataset size: {len(dataset)} images")
print(f"Batch shape: {images.shape}")   # should be [4, 3, 224, 224]
print(f"Labels: {labels}")              # should be mix of 0s and 1s
print("✅ Dataset pipeline working!")