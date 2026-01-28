from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import os

class Image_Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.img_dir = data_dir
        self.transform = transform
        
        # We only need the list of image files.
        # We will assume the mask has the *exact same file name*
        # as the image.
        self.image_files = [
            f for f in os.listdir(self.img_dir)
            if f.endswith(('.jpg', '.png', '.jpeg'))
        ]
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Get the file name from the image list
        img_file_name = self.image_files[idx]
        
        # Create the full paths for both image and mask
        img_path = os.path.join(self.img_dir, img_file_name)
        # --- 1. Load Image and Mask ---
        # Load image as RGB (3 channels)
        image = Image.open(img_path).convert('RGB')

        # --- 2. Apply Synchronized Transforms ---
        # We must apply the *same* random transformations (like flips)
        # to both the image and the mask. We do this by setting a
        # fixed random seed before each transform call.
        if self.transform:
            torch.manual_seed(42)
            image = self.transform(image)

        # --- 3. Return Image ---        
        # The result is a 3-channel tensor: [3, H, W]
        return image
    
def load_Image_Dataloader(data_dir, transform_func = None):
    dataset = Image_Dataset(data_dir, transform = transform_func)
    dataloader = DataLoader(
        dataset,
        batch_size = 1,
        shuffle = True
    )
    return dataloader
    
