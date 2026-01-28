from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import os

class Image_Mask_Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.base_dir = data_dir
        self.img_dir = os.path.join(self.base_dir, 'images')
        self.mask_dir = os.path.join(self.base_dir, 'masks')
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
        mask_path = os.path.join(self.mask_dir, img_file_name.split('.')[0]+"_mask.png")
        
        # --- 1. Load Image and Mask ---
        # Load image as RGB (3 channels)
        image = Image.open(img_path).convert('RGB')
        # Load mask as Grayscale 'L' (1 channel)
        mask = Image.open(mask_path).convert('L') 

        # --- 2. Apply Synchronized Transforms ---
        # We must apply the *same* random transformations (like flips)
        # to both the image and the mask. We do this by setting a
        # fixed random seed before each transform call.
        if self.transform:
            # Get a unique seed for this item
            seed = torch.randint(0, 2**32, (1,)).item()
            
            # Apply transform to image
            torch.manual_seed(seed)
            image = self.transform(image)
            
            # Apply *same* transform to mask
            torch.manual_seed(seed)
            mask = self.transform(mask)

        # --- 3. Combine Image and Mask ---
        # After transforms, image is [3, H, W] and mask is [1, H, W]
        # We stack them on the channel dimension (dim=0)

        combined_input = torch.cat([image, mask], dim=0)
        
        # The result is a 4-channel tensor: [4, H, W]
        return combined_input
    
def load_Image_Mask_Dataloader(data_dir, transform_func = None):
    dataset = Image_Mask_Dataset(data_dir, transform = transform_func)
    dataloader = DataLoader(
        dataset,
        batch_size = 4,
        shuffle = True
    )
    return dataloader
    
