import torch
from torch import nn
from tqdm import tqdm
import itertools
import random

from backbone.abnormal_aware import AbnormalAwareNetwork
from backbone.generator import UNet
from backbone.discriminator import Discriminator
from losses import *
from data import *
from utils import crop_masked_and_resize

class Anomaly_GAN():
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.G_norm_abnorm = UNet(in_channels=4, out_channels=3).to(self.device)
        self.G_abnorm_norm = UNet(in_channels=4, out_channels=3).to(self.device)

        self.D1_norm = Discriminator(in_channels=3).to(self.device)
        self.D2_norm = Discriminator(in_channels=3).to(self.device)
        self.D1_abnorm = Discriminator(in_channels=3).to(self.device)
        self.D2_abnorm = Discriminator(in_channels=3).to(self.device)

        self.AbnormalAwareNet = AbnormalAwareNetwork().to(self.device)

        self.G_abnorm_norm_opt = torch.optim.Adam(self.G_abnorm_norm.parameters(), lr=0.0002)
        self.G_norm_abnorm_opt = torch.optim.Adam(self.G_norm_abnorm.parameters(), lr=0.0002)
        self.D1_norm_opt = torch.optim.Adam(self.D1_norm.parameters(), lr=0.0002)
        self.D2_norm_opt = torch.optim.Adam(self.D2_norm.parameters(), lr=0.0002)
        self.D1_abnorm_opt = torch.optim.Adam(self.D1_abnorm.parameters(), lr=0.0002)
        self.D2_abnorm_opt = torch.optim.Adam(self.D2_abnorm.parameters(), lr=0.0002)

        self.AbnormalAwareNet_opt = torch.optim.Adam(self.AbnormalAwareNet.parameters(), lr = 0.0002)

        self.bce_logits = nn.BCEWithLogitsLoss(reduction='mean')

        #hyperparameters 
        self.lambda1 = 0.5
        self.lambda_cyc = 10.0
        self.lambda_aware = 1.0

    def summary(self):
        print("Generator G_norm_abnorm:")
        print(self.G_norm_abnorm)
        print("\nGenerator G_abnorm_norm:")
        print(self.G_abnorm_norm)
        print("\nDiscriminator D1_norm:")
        print(self.D1_norm)
        print("\nDiscriminator D2_norm:")
        print(self.D2_norm)
        print("\nDiscriminator D1_abnorm:")
        print(self.D1_abnorm)
        print("\nDiscriminator D2_abnorm:")
        print(self.D2_abnorm)
        print("\nAbnormal Aware Network:")
        print(self.AbnormalAwareNet)

    ##NOTE:
    # 1. Full Anomaly-GAN loss is used on the generators and the abnormal aware network
    # 2. Meanwhile, discriminators are optimized by their own losses

    def train(self, abnormal_image_mask_dataloader, normal_image_mask_dataloader, epochs = 100):
        #set all models to train mode
        for model in (
            self.D1_abnorm,
            self.D2_abnorm,
            self.D1_norm,
            self.D2_norm,
            self.G_abnorm_norm,
            self.G_norm_abnorm,
            self.AbnormalAwareNet
        ):
            model.train()

        #use abnormal image as anchor. This means cycling over normal_images_mask instead
        normal_iter = iter(itertools.cycle(normal_image_mask_dataloader))
        
        for epoch in tqdm(range(epochs), unit="Epoch", desc = "Training Anomaly-GAN"):
            for b, abnormal_image_mask in enumerate(abnormal_image_mask_dataloader):
                normal_image_mask = next(normal_iter)

                abnormal_image = abnormal_image_mask[:, 0:3, :, :].to(self.device)
                m_prior = abnormal_image_mask[:, 3:4, : , :].to(self.device)

                normal_image = normal_image_mask[:, 0:3, :, :].to(self.device)
                m_exp = normal_image_mask[:, 3:4, :, :].to(self.device)
            
                #Generator phase
                m_exp, F_abnorm, F_normal_recon = self.generator_normal_abnormal_normal_forward(normal_image, m_exp)
                m_prior, F_norm, F_abnormal_recon = self.generator_abnormal_normal_abnormal_forward(abnormal_image, m_prior)

                self.cycle_consistency_loss = cycle_consistency_loss(F_normal_recon, normal_image, F_abnormal_recon, abnormal_image)

                #discriminator phase
                ## Abnormal images
                MF_abnorm = crop_masked_and_resize(F_abnorm, m_exp)
                MI_abnorm = crop_masked_and_resize(abnormal_image, m_prior)
                ### feed MF_abnorm, MI_abnorm, F_abnorm, abnormal_image to D1_abnorm and D2_abnorm
                self.d1_abnorm_loss = self.discriminator_train(F_abnorm, MF_abnorm, abnormal_image, MI_abnorm, disc_type = "d1_abnorm")
                self.d2_abnorm_loss = self.discriminator_train(F_abnorm, MF_abnorm, abnormal_image, MI_abnorm, disc_type = "d2_abnorm")

                ## Normal images
                MF_norm = crop_masked_and_resize(F_norm, m_prior)
                MI_norm = crop_masked_and_resize(normal_image, m_exp)
                ### feed MF_norm, MI_norm, F_norm, normal_image to D1_norm and D2_norm
                self.d1_norm_loss = self.discriminator_train(F_norm, MF_norm, normal_image, MI_norm, disc_type= "d1_norm")
                self.d2_norm_loss = self.discriminator_train(F_norm, MF_norm, normal_image, MI_norm, disc_type= "d2_norm")

                ## Get loss for GAN
                ### Compute adversarial logits without detach
                d1_abnorm_fake_logits = self.D1_abnorm(MF_abnorm, F_abnorm)
                d2_abnorm_fake_logits = self.D2_abnorm(MF_abnorm, F_abnorm)

                d1_norm_fake_logits = self.D1_norm(MF_norm, F_norm)
                d2_norm_fake_logits = self.D2_norm(MF_norm, F_norm)

                self.G_norm_abnorm_loss = bce_logits(d1_abnorm_fake_logits, torch.ones_like(d1_abnorm_fake_logits)) \
                                            + self.lambda1 * bce_logits(d2_abnorm_fake_logits, torch.ones_like(d2_abnorm_fake_logits))
                self.G_abnorm_norm_loss = bce_logits(d1_norm_fake_logits, torch.ones_like(d1_norm_fake_logits)) \
                                            + self.lambda1 * bce_logits(d2_norm_fake_logits, torch.ones_like(d2_norm_fake_logits))
                self.L_gan = self.G_norm_abnorm_loss + self.G_abnorm_norm_loss

                #abnormal aware network phase
                self.abnormal_aware_net_loss = self.abnormal_aware_network_train(
                    MF_abnorm, MI_abnorm,
                    MF_norm, MI_norm
                )

                #Calculate loss full
                L_anomaly_gan = self.L_gan + self.lambda_cyc * self.cycle_consistency_loss + self.lambda_aware * self.abnormal_aware_net_loss
                
                self.G_abnorm_norm_opt.zero_grad()
                self.G_norm_abnorm_opt.zero_grad()
                self.AbnormalAwareNet_opt.zero_grad()

                L_anomaly_gan.backward()

                self.G_norm_abnorm_opt.step()
                self.G_abnorm_norm_opt.step()
                self.AbnormalAwareNet_opt.step()

                # ----- logging (optional) -----
                if b % 10 == 0:
                    print(f"Epoch[{epoch}] Batch[{b}] D_losses: d1_abn={self.d1_abnorm_loss:.4f}, d2_abn={self.d2_abnorm_loss:.4f}, d1_n={self.d1_norm_loss:.4f}, d2_n={self.d2_norm_loss:.4f}")
                    print(f"           G_losses: L_gan={self.L_gan.item():.4f}, L_cyc={self.cycle_consistency_loss.item():.4f}, L_aware={self.abnormal_aware_net_loss.item():.4f}, L_anomaly_gan={L_anomaly_gan.item():.4f}")

                self.abnormal_aware_net_loss = None
                self.cycle_consistency_loss = None
                self.d1_abnorm_loss = None
                self.d2_abnorm_loss = None
                self.d1_norm_loss = None
                self.d2_norm_loss = None
                self.G_abnorm_norm_loss = None
                self.G_norm_abnorm_loss = None


    def generator_normal_abnormal_normal_forward(self, normal_images, mask): #forward pass for this cycle
        #pass to gan norm2abnorm, keep mask and generated abnormal images as m_exp, F_abnorm
        #also keep the reconstructed output as F_normal_recon\
        norm_abnl_input = torch.cat([normal_images,mask], dim = 1)
        
        F_abnorm = self.G_norm_abnorm(norm_abnl_input)

        #prepare input for reconstruction
        recon_input = torch.cat([F_abnorm, mask],dim = 1)

        #pass to gan abnorm2norm
        F_normal_recon = self.G_abnorm_norm(recon_input)
        return mask, F_abnorm, F_normal_recon
        
    def generator_abnormal_normal_abnormal_forward(self, abnormal_images, mask): #forward pass for this cycle
        #pass to gan abnorm2norm, keep mask and generated normal images as m_prior, F_norm
        #also keep the reconstructed output as F_abnormal_recon\
        abnl_norm_input = torch.cat([abnormal_images, mask], dim = 1)

        F_norm = self.G_abnorm_norm(abnl_norm_input)

        #prepare input for reconstruction
        recon_input = torch.cat([F_norm, mask], dim = 1)

        #pass to gan norm2abnorm
        F_abnormal_recon = self.G_norm_abnorm(recon_input)
        return mask, F_norm, F_abnormal_recon

    def discriminator_train(self, generated_images, MF, real_images, MI, disc_type: str = None):
        key = disc_type.lower()
        if key == 'd1_abnorm':
            model = self.D1_abnorm
            opt = self.D1_abnorm_opt
        elif key == 'd1_norm':
            model = self.D1_norm
            opt = self.D1_norm_opt
        elif key == 'd2_abnorm':
            model = self.D2_abnorm
            opt = self.D2_abnorm_opt
        elif key == 'd2_norm':
            model = self.D2_norm
            opt = self.D2_norm_opt
        else:
            raise ValueError("Discriminator type not defined!")
        
        opt.zero_grad()
        logits_real = model(MI, real_images)
        logits_fake = model(MF.detach(), generated_images.detach()) #to avoid gradients from generator
        
        if key.split('_')[0] == 'd1':
            loss = discriminator_d1_loss(logits_real, logits_fake)
        elif key.split('_')[0] == 'd2':
            loss = discriminator_d2_loss(logits_real, logits_fake)
        else:
            raise ValueError("Discriminator type for loss not recognized!")
        
        loss.backward()
        opt.step()
        return loss

    def abnormal_aware_network_train(
            self, cropped_MF_abnorm, cropped_MI_abnorm, 
            cropped_MF_norm, cropped_MI_norm
        ):
        loss = abnormal_aware_loss(
            self.AbnormalAwareNet,
            cropped_MF_norm, cropped_MI_norm, cropped_MF_abnorm, cropped_MI_abnorm
        )
        return loss


    

    



