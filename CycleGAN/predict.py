from train import *
from data import *

import argparse
import os

import torch
from torchvision.transforms import Compose, ToTensor, Normalize
from torchvision.utils import save_image
from backbone.generator import UNet


parser = argparse.ArgumentParser()
parser.add_argument(
    '--data_dir',
    type = str,
    help = 'Path to data. Inside it should contain base images for generating defects',
    required=True
)
parser.add_argument(
    '--model_dir',
    type = str,
    help = 'Path to abnormal image generator',
    required=True
)
parser.add_argument(
    '--out_dir',
    type=str,
    help='Where to save generated images (default: <model_dir>/generated)',
    default=None
)
args = parser.parse_args()

def _find_model_path(model_dir: str):
    """Return a .pth path. If model_dir is a file, return it. If directory, preferentially pick
    file containing 'normal_to_abnormal' or 'normal', else the first .pth found."""
    if os.path.isfile(model_dir):
        return model_dir
    if not os.path.isdir(model_dir):
        raise ValueError(f"model_dir {model_dir} is not a file or directory.")

    pths = [p for p in os.listdir(model_dir) if p.lower().endswith('.pth')]
    if len(pths) == 0:
        raise FileNotFoundError(f"No .pth files found in directory {model_dir}")
    # prefer any with 'normal_to_abnormal' or 'normal' in name
    for name in pths:
        if 'normal_to_abnormal' in name.lower() or 'normal' == os.path.splitext(name)[0].lower():
            return os.path.join(model_dir, name)
    # fallback: return first
    return os.path.join(model_dir, pths[0])

def _load_state_dict_flex(model: torch.nn.Module, path: str, device):
    """Try common formats for saved checkpoints and load into model."""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):
        # common keys
        for key in ("state_dict", "model_state_dict", "net", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                try:
                    model.load_state_dict(ckpt[key])
                    return
                except Exception:
                    pass
        # maybe the dict itself is the state_dict
        try:
            model.load_state_dict(ckpt)
            return
        except Exception:
            # try to detect nested dict that looks like a state_dict
            for v in ckpt.values():
                if isinstance(v, dict):
                    try:
                        model.load_state_dict(v)
                        return
                    except Exception:
                        pass
            raise RuntimeError(f"Unable to load checkpoint keys from {path}; keys: {list(ckpt.keys())[:10]}")
    else:
        # probably a raw state dict tensor? unlikely but try
        try:
            model.load_state_dict(ckpt)
        except Exception as e:
            raise RuntimeError(f"Loaded object is not a dict/state_dict that can be loaded into model: {e}")

def main():
    base_dir = args.data_dir
    data_transformation = Compose(
        [
            ToTensor(),
            # If your training used Normalize((0.5,)*3,(0.5,)*3) enable below and the script will handle denorm.
            # Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
        ]
    )

    # loading images
    OK_dataloader = load_Image_Dataloader(base_dir, transform_func=data_transformation)
    print(f"Finished loading base OK data from {base_dir} (num batches: {len(OK_dataloader)})")

    # loading model
    model_dir = args.model_dir
    model_path = _find_model_path(model_dir)
    print(f"Using model file: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # instantiate generator (normal->abnormal)
    G_norm_abnorm = UNet(in_channels=3, out_channels=3).to(device)
    _load_state_dict_flex(G_norm_abnorm, model_path, device)
    G_norm_abnorm.eval()
    print("Loaded generator and set to eval mode.")

    # prepare output folder
    out_base = args.out_dir if args.out_dir is not None else "generated"
    os.makedirs(out_base, exist_ok=True)

    counter = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(OK_dataloader):
            if isinstance(batch, (list, tuple)):
                imgs = batch[0].to(device)
            else:
                imgs = batch.to(device)

            # # ensure shape (B,C,H,W)
            # if imgs.dim() == 3:
            #     imgs = imgs.unsqueeze(0)

            # forward
            fake = G_norm_abnorm(imgs)

            # save each image individually
            B = fake.size(0)
            for i in range(B):
                out_fn = os.path.join(out_base, f"gen_{counter:06d}.png")
                # save_image expects (C,H,W) in [0,1]
                save_image(fake[i], out_fn)
                counter += 1

            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {counter} images, saved to {out_base}")

    print(f"Done — total generated images: {counter}. Saved in: {out_base}")


if __name__ == '__main__':
    main()