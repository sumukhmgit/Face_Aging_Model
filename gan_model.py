import itertools

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid

from preprocessing.dataset import ImagetoImageDataset
from model import Generator, Discriminator

class AgingGAN(pl.LightningModule):
    """
    CycleGAN model for face aging (domain A -> domain B).
    """
    def __init__(self, hparams):
        super(AgingGAN, self).__init__()
        self.save_hyperparameters(hparams)
        # Generators and Discriminators
        self.genA2B = Generator(ngf=self.hparams['ngf'], n_residual_blocks=self.hparams['n_blocks'])
        self.genB2A = Generator(ngf=self.hparams['ngf'], n_residual_blocks=self.hparams['n_blocks'])
        self.disGA = Discriminator(ndf=self.hparams['ndf'])
        self.disGB = Discriminator(ndf=self.hparams['ndf'])
        # placeholders for logging
        self.generated_A = None
        self.generated_B = None
        self.real_A = None
        self.real_B = None

    def forward(self, x):
        # Forward using generator A2B by default
        return self.genA2B(x)

    def training_step(self, batch, batch_idx, optimizer_idx):
        real_A, real_B = batch  # Domain A (young), Domain B (old)

        # Generator update
        if optimizer_idx == 0:
            # Identity loss
            same_B = self.genA2B(real_B)
            loss_identity_B = F.l1_loss(same_B, real_B) * self.hparams['identity_weight']
            same_A = self.genB2A(real_A)
            loss_identity_A = F.l1_loss(same_A, real_A) * self.hparams['identity_weight']
            # GAN loss
            fake_B = self.genA2B(real_A)
            pred_fake = self.disGB(fake_B)
            loss_GAN_A2B = F.mse_loss(pred_fake, torch.ones_like(pred_fake)) * self.hparams['adv_weight']
            fake_A = self.genB2A(real_B)
            pred_fake = self.disGA(fake_A)
            loss_GAN_B2A = F.mse_loss(pred_fake, torch.ones_like(pred_fake)) * self.hparams['adv_weight']
            # Cycle consistency loss
            recovered_A = self.genB2A(fake_B)
            loss_cycle_ABA = F.l1_loss(recovered_A, real_A) * self.hparams['cycle_weight']
            recovered_B = self.genA2B(fake_A)
            loss_cycle_BAB = F.l1_loss(recovered_B, real_B) * self.hparams['cycle_weight']
            # Total generator loss
            g_loss = (loss_identity_A + loss_identity_B +
                      loss_GAN_A2B + loss_GAN_B2A +
                      loss_cycle_ABA + loss_cycle_BAB)
            self.generated_B = fake_B
            self.generated_A = fake_A
            self.real_A = real_A
            self.real_B = real_B
            # Logging
            self.log('Loss/Generator', g_loss, prog_bar=True)
            if batch_idx % 500 == 0:
                # Log example images to TensorBoard
                self.genA2B.eval()
                self.genB2A.eval()
                fake_A = self.genB2A(real_B)
                fake_B = self.genA2B(real_A)
                self.logger.experiment.add_image('Real/A', make_grid(self.real_A, normalize=True), self.current_epoch)
                self.logger.experiment.add_image('Real/B', make_grid(self.real_B, normalize=True), self.current_epoch)
                self.logger.experiment.add_image('Generated/A', make_grid(fake_A, normalize=True), self.current_epoch)
                self.logger.experiment.add_image('Generated/B', make_grid(fake_B, normalize=True), self.current_epoch)
                self.genA2B.train()
                self.genB2A.train()
            return {'loss': g_loss}

        # Discriminator update
        if optimizer_idx == 1:
            # Discriminator A (real A vs fake A)
            pred_real = self.disGA(real_A)
            loss_D_real = F.mse_loss(pred_real, torch.ones_like(pred_real))
            fake_A = self.generated_A.detach()
            pred_fake = self.disGA(fake_A)
            loss_D_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
            loss_D_A = (loss_D_real + loss_D_fake) * 0.5
            # Discriminator B (real B vs fake B)
            pred_real = self.disGB(real_B)
            loss_D_real = F.mse_loss(pred_real, torch.ones_like(pred_real))
            fake_B = self.generated_B.detach()
            pred_fake = self.disGB(fake_B)
            loss_D_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
            loss_D_B = (loss_D_real + loss_D_fake) * 0.5
            d_loss = loss_D_A + loss_D_B
            self.log('Loss/Discriminator', d_loss, prog_bar=True)
            return {'loss': d_loss}

    def configure_optimizers(self):
        g_optim = torch.optim.Adam(itertools.chain(self.genA2B.parameters(), self.genB2A.parameters()),
                                   lr=self.hparams['lr'], betas=(0.5, 0.999),
                                   weight_decay=self.hparams['weight_decay'])
        d_optim = torch.optim.Adam(itertools.chain(self.disGA.parameters(), self.disGB.parameters()),
                                   lr=self.hparams['lr'], betas=(0.5, 0.999),
                                   weight_decay=self.hparams['weight_decay'])
        return [g_optim, d_optim], []

    def train_dataloader(self):
        # Data augmentation and transformations
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize((self.hparams['img_size'] + 50, self.hparams['img_size'] + 50)),
            transforms.RandomCrop(self.hparams['img_size']),
            transforms.RandomRotation(degrees=(0, int(self.hparams['augment_rotation']))),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        dataset = ImagetoImageDataset(self.hparams['domainA_dir'], self.hparams['domainB_dir'], transform=train_transform)
        loader = DataLoader(dataset, batch_size=self.hparams['batch_size'],
                            shuffle=True, num_workers=self.hparams['num_workers'])
        return loader
