from train import *
from data import *

import argparse
import os

import torch
from torchvision.transforms import Compose, ToTensor, Normalize


parser = argparse.ArgumentParser()
parser.add_argument(
    '--data_dir',
    type = str,
    help = 'Path to data. Must contain folder named NG and OK. Inside, it should contain images'
)
args = parser.parse_args()

def main():
    base_dir = args.data_dir
    NG_dir = os.path.join(base_dir,'NG')
    OK_dir = os.path.join(base_dir, 'OK')

    try:
        print("NG data folder exists? ", os.path.exists(NG_dir))
        print("OK data folder exists? ", os.path.exists(OK_dir))
    except Exception as e:
        raise ValueError(e)
    
    data_transformation = Compose(
        [
            ToTensor(),
            #Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
        ]
    )
    NG_dataloader = load_Image_Dataloader(NG_dir, transform_func=data_transformation)
    print("Finished loading NG data!")
    OK_dataloader = load_Image_Dataloader(OK_dir, transform_func=data_transformation)
    print("Finished loading OK data!")

    CycleGANModule = CycleGANTrainer(
        lr= 2e-3, 
        lr_decay_start= 5,
        early_stopping_delta= 0.00001,
        early_stopping_monitor= 'loss_G_gan',
        early_stopping_patience= 20,
        early_stopping_mode = "min",
        early_stopping_save_best= True,
        lambda_id=2.5,
        lambda_cyc= 2.5, 
        pool_size= 20, 
        use_lsgan=True)
    CycleGANModule.train(NG_dataloader, OK_dataloader, 150)

    #get the generators
    normal_to_abnormal = CycleGANModule.G_norm_abnorm
    abnormal_to_normal = CycleGANModule.G_abnorm_norm

    if normal_to_abnormal != None and abnormal_to_normal != None:
        print("Saving model!")
        try:
            base = 'exported_models/final_models'
            os.makedirs(base, exist_ok = True)
            torch.save(normal_to_abnormal.state_dict(), f'{base}/normal_to_abnormal_model.pth')
            print(f"Normal to Abnormal Generator saved to {base}/normal_to_abnormal_model.pth")

            torch.save(abnormal_to_normal.state_dict(), f'{base}/abnormal_to_normal_model.pth')
            print(f"Abormal to Normal Generator saved to {base}/abnormal_to_abnormal_model.pth")
        except Exception as e:
            raise ValueError(e)

if __name__ == '__main__':
    main()