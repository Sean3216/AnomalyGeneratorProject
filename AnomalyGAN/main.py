from train import *
from data import *

import argparse
import os

import torch
from torchvision import transforms


parser = argparse.ArgumentParser()
parser.add_argument(
    '--data_dir',
    type = str,
    help = 'Path to data. Must contain folder named prior and expert. Inside, it should contain images and masks'
)
args = parser.parse_args()

def main():
    base_dir = args.data_dir
    prior_dir = os.path.join(base_dir,'prior')
    expert_dir = os.path.join(base_dir, 'expert')

    try:
        print("Prior data folder exists? ", os.path.exists(prior_dir))
        print("Expert data folder exists? ", os.path.exists(expert_dir))
    except Exception as e:
        raise ValueError(e)
    
    data_transformation = transforms.Compose(
        [
            transforms.ToTensor()
        ]
    )
    prior_dataloader = load_Image_Mask_Dataloader(prior_dir, transform_func=data_transformation)
    print("Finished loading prior data!")
    expert_dataloader = load_Image_Mask_Dataloader(expert_dir, transform_func=data_transformation)
    print("Finished loading expert data!")

    Anomaly_GAN_model = Anomaly_GAN()
    Anomaly_GAN_model.train(prior_dataloader, expert_dataloader, 150)

    #get the generators
    normal_to_abnormal = Anomaly_GAN_model.G_norm_abnorm
    abnormal_to_normal = Anomaly_GAN_model.G_abnorm_norm

    if normal_to_abnormal != None and abnormal_to_normal != None:
        print("Saving model!")
        try:
            os.makedirs("trained_models/")
            torch.save(normal_to_abnormal.state_dict(), 'trained_models/normal_to_abnormal_model.pth')
            print("Normal to Abnormal Generator saved to trained_models/normal_to_abnormal_model.pth")

            torch.save(abnormal_to_normal.state_dict(), 'trained_models/abnormal_to_normal_model.pth')
            print("Abormal to Normal Generator saved to trained_models/abnormal_to_abnormal_model.pth")
        except Exception as e:
            raise ValueError(e)

if __name__ == '__main__':
    main()