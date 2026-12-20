import random
import os
import torch
import numpy as np
import copy
from torch.utils.data import DataLoader
import torch.nn as nn

from networks.ae import AE
from networks.ae_qb import AE_QB
from networks.aeu_qb import AEU_QB
from networks.mem_ae import MemAE
from networks.aeu import AEU
from networks.vae import VAE
from networks.ganomaly import Ganomaly
from networks.constrained_ae import ConstrainedAE
from networks.unet import UNet
from networks.unet_qb import UNet_QB

from dataloaders.data_utils import get_transform, get_data_path
from dataloaders.dataload import MedAD, BraTSAD, OCT2017, ColonAD, ISIC2018, CpChildA, Camelyon16AD
import wandb
from thop import profile
from utils.losses import *


class BaseWorker:
    def __init__(self, opt):
        self.logger = None
        self.opt = opt
        self.seed = None
        self.train_set = None
        self.test_set = None
        self.train_loader = None
        self.test_loader = None
        self.scheduler = None
        self.optimizer = None

        self.net = None
        self.criterion = None

    def set_gpu_device(self):
        torch.cuda.set_device(self.opt.gpu)
        print("=> Set GPU device: {}".format(self.opt.gpu))

    def set_seed(self):
        self.seed = self.opt.train['seed']
        if self.seed is None:
            self.seed = np.random.randint(1, 999999)
        random.seed(self.seed)
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        # v31: fixed input size -> let cuDNN pick the fastest kernels; allow TF32 for fp32 matmuls
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')

    def set_network_loss(self):
        if self.opt.model['name'] in ['ae', 'ceae', 'ae-ssim', 'ae-l1', 'ae-perceptual']:
            self.net = AE(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                          base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                          mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                          en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            if self.opt.model['name'] == 'ae-ssim':
                self.criterion = SSIMLoss()
            elif self.opt.model['name'] == 'ae-l1':
                self.criterion = L1Loss()
            elif self.opt.model['name'] == 'ae-perceptual':
                self.criterion = RelativePerceptualL1Loss()
            else:
                self.criterion = AELoss()
        elif self.opt.model['name'] in ['ae-qb']:
            self.net = AE_QB(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                          base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                          mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                          en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"],
                          epsilon=self.opt.model['epsilon'])
            self.criterion = AE_QBLoss(firing_rate_cost_weight=self.opt.model['firing_rate_cost_weight'])
        elif self.opt.model['name'] in ['aeu-qb']:
            self.net = AEU_QB(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                          base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                          mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                          en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"],
                          epsilon=self.opt.model['epsilon'])
            self.criterion = AEU_QBLoss(firing_rate_cost_weight=self.opt.model['firing_rate_cost_weight'])
        elif self.opt.model['name'] in ['aeu-perceptual-qb']:
            self.net = AEU_QB(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                          base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                          mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                          en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"],
                          epsilon=self.opt.model['epsilon'])
            self.criterion = AEU_Perceptual_QBLoss(
                firing_rate_cost_weight=self.opt.model['firing_rate_cost_weight'],
                perceptual_loss_weight=self.opt.model['perceptual_loss_weight']
            )
        elif self.opt.model['name'] == 'ae-spatial':
            self.net = AE(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                          base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                          mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                          en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"],
                          spatial=True)
            self.criterion = AELoss()
        elif self.opt.model['name'] == 'ae-grad':
            self.net = AE(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                          base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                          mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                          en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            self.criterion = AELoss(grad_score=True)
        elif self.opt.model['name'] == 'constrained-ae':
            self.net = ConstrainedAE(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                                     base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                                     mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                                     en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            self.criterion = ConstrainedAELoss()
        elif self.opt.model['name'] == 'memae':
            self.net = MemAE(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                             base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                             mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                             en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            self.criterion = MemAELoss()
        elif self.opt.model['name'] == 'aeu':
            self.net = AEU(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                           base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                           mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                           en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            self.criterion = AEULoss()
        elif 'vae' in self.opt.model['name']:
            self.net = VAE(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                           base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                           mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                           en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            if self.opt.model['name'] == 'vae':
                self.criterion = VAELoss()
            elif self.opt.model['name'] == 'vae-elbo':
                self.criterion = VAELoss(grad='elbo')
            elif self.opt.model['name'] == 'vae-kl':
                self.criterion = VAELoss(grad='kl')
            elif self.opt.model['name'] == 'vae-rec':
                self.criterion = VAELoss(grad='rec')
            elif self.opt.model['name'] == 'vae-combi':
                self.criterion = VAELoss(grad='combi')
            else:
                raise Exception("Invalid VAE model: {}".format(self.opt.model['name']))
        elif self.opt.model['name'] == 'ganomaly':
            self.net = Ganomaly(input_size=self.opt.model['input_size'], in_planes=self.opt.model['in_c'],
                                base_width=self.opt.model['base_width'], expansion=self.opt.model['expansion'],
                                mid_num=self.opt.model['hidden_num'], latent_size=self.opt.model['ls'],
                                en_num_layers=self.opt.model["en_depth"], de_num_layers=self.opt.model["de_depth"])
            self.criterion = GANomalyLoss()
        elif self.opt.model['name'] == 'dae':
            self.net = UNet(in_channels=self.opt.model['in_c'], n_classes=self.opt.model['in_c'])
            self.criterion = AELoss()
        elif self.opt.model['name'] == 'unet-qb' and self.opt.model.get('arch', 'unet') == 'vit':
            # v34: Transformer autoencoder with one QB layer (architecture-independence experiment)
            from networks.vit_qb import ViT_QB
            self.net = ViT_QB(
                in_channels=self.opt.model['in_c'], image_size=self.opt.model['input_size'],
                patch=self.opt.model.get('vit_patch', 8), dim=self.opt.model.get('vit_dim', 384),
                enc_depth=self.opt.model.get('vit_depth', 6), dec_depth=self.opt.model.get('vit_depth', 6),
                heads=self.opt.model.get('vit_heads', 6), qb_per_token=self.opt.model.get('vit_qb_per_token', 128),
                epsilon=self.opt.model['epsilon'],
                bottleneck_type=self.opt.model.get('bottleneck_type', 'qb'),
                fsq_levels=self.opt.model.get('fsq_levels', 4))
            self.criterion = AEU_Perceptual_QBLoss(
                firing_rate_cost_weight=self.opt.model['firing_rate_cost_weight'],
                perceptual_loss_weight=self.opt.model['perceptual_loss_weight'],
                use_log_var=not self.opt.model['not_use_log_var'],
                use_KL_divergence=self.opt.model['use_KL_divergence'],
                rho = self.opt.model['rho']
            )
            self.criterion.perceptual_loss.shift_px = max(1, int(round(8 * self.opt.train['pixel_scale'])))
        elif self.opt.model['name'] == 'unet-qb':
            self.net = UNet_QB(
                in_channels=self.opt.model['in_c'], 
                n_classes=self.opt.model['in_c'],
                image_size=self.opt.model['input_size'],
                epsilon=self.opt.model['epsilon'],
                using_heaviside=self.opt.model['heaviside'],
                wf=self.opt.model['wf'],
                num_top_latent=self.opt.model['latent_size_with_noise'],
                attention_gate=self.opt.model['attention_gate'],
                using_identity_connection=self.opt.model['using_identity_connection'],
                top_mixer=self.opt.model['top_mixer'],
                top_attn_depth=self.opt.model['top_attn_depth'],
                norm_type=self.opt.model['norm_type'],
                top_pos=self.opt.model.get('top_pos', 'none'),
                depth=self.opt.model.get('depth', 5),
                latent_sizes_per_pixel=tuple(self.opt.model.get('skip_latent_sizes', (1, 2, 4, 8))) + (0,),
                max_channels=self.opt.model.get('max_channels', 0),
                top_mid_channels=self.opt.model.get('top_mid_channels', 32),
                bottleneck_type=self.opt.model.get('bottleneck_type', 'qb'),
                fsq_levels=self.opt.model.get('fsq_levels', 4)
            )
            self.criterion = AEU_Perceptual_QBLoss(
                firing_rate_cost_weight=self.opt.model['firing_rate_cost_weight'],
                perceptual_loss_weight=self.opt.model['perceptual_loss_weight'],
                use_log_var=not self.opt.model['not_use_log_var'],
                use_KL_divergence=self.opt.model['use_KL_divergence'],
                rho = self.opt.model['rho']
            )
            # keep the perceptual-loss shift at the same size relative to the image (8 px at 128 x 128)
            self.criterion.perceptual_loss.shift_px = max(1, int(round(8 * self.opt.train['pixel_scale'])))
        else:
            raise NotImplementedError("Unexpected model name: {}".format(self.opt.model['name']))
        self.net = self.net.cuda()

    def set_optimizer(self):
        self.optimizer = torch.optim.AdamW(self.net.parameters(), self.opt.train['lr'],
                                          weight_decay=self.opt.train['weight_decay'],
                                          fused=torch.cuda.is_available())
        # v33: per-epoch schedule (stepped at the end of each epoch in run_train)
        # (only the QBAE worker steps the scheduler; other benchmark methods keep a constant lr)
        if self.opt.train.get('lr_schedule', 'const') == 'cosine' and self.opt.model.get('name') == 'unet-qb':
            import math
            E = self.opt.train['epochs']
            W = max(0, int(self.opt.train.get('warmup_epochs', 0)))
            floor = self.opt.train.get('lr_min', 0.0) / self.opt.train['lr']
            def factor(e):  # e = number of completed epochs (0 for the first epoch)
                if e < W:
                    return (e + 1) / (W + 1)
                t = min(1.0, (e - W) / max(1, E - W))
                return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)
        else:
            self.scheduler = None

    def set_dataloader(self, test=False):
        data_path = get_data_path(dataset=self.opt.dataset)
        train_transform = get_transform(self.opt)
        test_transform = get_transform(self.opt)

        context_encoding = True if self.opt.model["name"] == "ceae" else False

        if self.opt.dataset in ['rsna', 'vin', 'brain', 'lag']:
            if not test:
                self.train_set = MedAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                       transform=train_transform, mode='train', context_encoding=context_encoding)
            self.test_set = MedAD(main_path=data_path, img_size=self.opt.model['input_size'], transform=test_transform,
                                  mode='test')
        elif self.opt.dataset == 'brats':
            if not test:
                self.train_set = BraTSAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                         transform=train_transform, mode='train', context_encoding=context_encoding)
            self.test_set = BraTSAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                    transform=test_transform, mode='test')
        elif self.opt.dataset == 'c16':
            if not test:
                self.train_set = Camelyon16AD(main_path=data_path, img_size=self.opt.model['input_size'],
                                              transform=train_transform, mode='train', n_channel=self.opt.model["in_c"],
                                              context_encoding=context_encoding)
            self.test_set = Camelyon16AD(main_path=data_path, img_size=self.opt.model['input_size'],
                                         transform=test_transform, mode='test', n_channel=self.opt.model["in_c"])
        elif self.opt.dataset == "isic":
            if not test:
                self.train_set = ISIC2018(main_path=data_path, img_size=self.opt.model['input_size'],
                                          transform=train_transform, mode='train', context_encoding=context_encoding,
                                          n_channel=self.opt.model["in_c"])
            self.test_set = ISIC2018(main_path=data_path, img_size=self.opt.model['input_size'],
                                     transform=test_transform, mode='test',
                                     n_channel=self.opt.model["in_c"])
        elif self.opt.dataset == "oct":
            if not test:
                self.train_set = OCT2017(main_path=data_path, img_size=self.opt.model['input_size'],
                                         transform=train_transform, mode='train')
            self.test_set = OCT2017(main_path=data_path, img_size=self.opt.model['input_size'],
                                    transform=test_transform, mode='test')
        elif self.opt.dataset == "colon":
            if not test:
                self.train_set = ColonAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                         transform=train_transform, mode='train', n_channel=self.opt.model["in_c"])
            self.test_set = ColonAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                    transform=test_transform, mode='test', n_channel=self.opt.model["in_c"])
        elif self.opt.dataset == 'cpchild':
            if not test:
                self.train_set = CpChildA(main_path=data_path, img_size=self.opt.model['input_size'],
                                          transform=train_transform, mode='train')
            self.test_set = CpChildA(main_path=data_path, img_size=self.opt.model['input_size'],
                                     transform=test_transform, mode='test')
        else:
            raise Exception("Invalid dataset: {}".format(self.opt.dataset))

        if not test:
            self.train_loader = DataLoader(self.train_set, batch_size=self.opt.train['batch_size'], shuffle=True,
                                           **self._loader_kwargs())
        self.test_loader = DataLoader(self.test_set, batch_size=self._test_batch_size(), shuffle=False,
                                      **self._loader_kwargs())

    def _test_batch_size(self):
        # other workers assume batch_size = 1 in evaluate(); AEU_QBWorker overrides this
        return 1

    def _loader_kwargs(self):
        nw = self.opt.train.get('num_workers', 0)
        return dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)

    def set_logging(self, test=False):
        example_in = torch.zeros((1, self.opt.model["in_c"],
                                  self.opt.model['input_size'], self.opt.model['input_size'])).cuda()

        # flops, params = profile(self.net, inputs=(example_in,))
        flops, params = profile(copy.deepcopy(self.net), inputs=(example_in,))
        flops, params = round(flops * 1e-6, 4), round(params * 1e-6, 4)  # 1e6 = M
        flops, params = str(flops) + "M", str(params) + "M"

        exp_configs = {"dataset": self.opt.dataset,
                       "model": self.opt.model["name"],
                       "in_channels": self.opt.model["in_c"],
                       "input_size": self.opt.model['input_size'],

                       "base_width": self.opt.model['base_width'],
                       "expansion": self.opt.model['expansion'],
                       "mid_num": self.opt.model['hidden_num'],
                       "latent_size": self.opt.model['ls'],
                       "en_num_layers": self.opt.model["en_depth"],
                       "de_num_layers": self.opt.model["de_depth"],

                       "epsilon": self.opt.model['epsilon'],
                       "firing_rate_cost_weight": self.opt.model['firing_rate_cost_weight'],
                       "perceptual_loss_weight": self.opt.model['perceptual_loss_weight'],
                       "using_identity_connection": self.opt.model['using_identity_connection'],
                       "attention_gate": self.opt.model['attention_gate'],
                       "use_KL_divergence": self.opt.model['use_KL_divergence'],
                       "rho": self.opt.model['rho'],
                       "not_use_log_var": self.opt.model['not_use_log_var'],
                       "wf": self.opt.model['wf'],
                       "latent_size_with_noise": self.opt.model['latent_size_with_noise'],
                       "top_mixer": self.opt.model.get('top_mixer'),
                       "top_attn_depth": self.opt.model.get('top_attn_depth'),
                       "top_pos": self.opt.model.get('top_pos'),
                       "depth": self.opt.model.get('depth'),
                       "skip_latent_sizes": ",".join(str(v) for v in self.opt.model.get('skip_latent_sizes', ())),
                       "max_channels": self.opt.model.get('max_channels'),
                       "top_mid_channels": self.opt.model.get('top_mid_channels'),
                       "norm_type": self.opt.model.get('norm_type'),
                       "full_eval": self.opt.test.get('full_eval'),
                       "ldp_samples": self.opt.test.get('ldp_samples'),
                       "grad_clip": self.opt.train.get('grad_clip'),
                       "lr_schedule": self.opt.train.get('lr_schedule'),
                       "warmup_epochs": self.opt.train.get('warmup_epochs'),
                       "lr_min": self.opt.train.get('lr_min'),
                       "test_batch_size": self._test_batch_size(),
                       "perceptual_bf16": self.opt.train.get('perceptual_bf16'),

                       "epochs": self.opt.train["epochs"],
                       "batch_size": self.opt.train["batch_size"],
                       "lr": self.opt.train["lr"],
                       "weight_decay": self.opt.train["weight_decay"],
                       "noise_level": self.opt.train["noise_level"],
                       "seed": self.seed,

                       "num_params": params,
                       "FLOPs": flops}

        if not test:
            self.logger = wandb.init(project=self.opt.project_name, config=exp_configs)
        print("============= Configurations =============")
        for key, values in exp_configs.items():
            print(key + ":" + str(values))
        print()

    def close_network_grad(self):
        for param in self.net.parameters():
            param.requires_grad = False

    def enable_network_grad(self):
        for param in self.net.parameters():
            param.requires_grad = True

    def set_test_loader(self):
        """ Use for only evaluation"""
        data_path = get_data_path(dataset=self.opt.dataset)
        test_transform = get_transform(self.opt)
        if self.opt.dataset in ['rsna', 'vin', 'brain', 'lag']:
            self.test_set = MedAD(main_path=data_path, img_size=self.opt.model['input_size'], transform=test_transform,
                                  mode='test')
        elif self.opt.dataset == 'brats':
            self.test_set = BraTSAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                    transform=test_transform, mode='test')
        elif self.opt.dataset == 'c16':
            self.test_set = Camelyon16AD(main_path=data_path, img_size=self.opt.model['input_size'],
                                         transform=test_transform, mode='test', n_channel=self.opt.model["in_c"])
        elif self.opt.dataset == "oct":
            self.test_set = OCT2017(main_path=data_path, img_size=self.opt.model['input_size'],
                                    transform=test_transform, mode='test')
        elif self.opt.dataset == "colon":
            self.test_set = ColonAD(main_path=data_path, img_size=self.opt.model['input_size'],
                                    transform=test_transform, mode='test', n_channel=self.opt.model["in_c"])
        elif self.opt.dataset == "isic":
            self.test_set = ISIC2018(main_path=data_path, img_size=self.opt.model['input_size'],
                                     transform=test_transform, mode='test')
        elif self.opt.dataset == 'cpchild':
            self.test_set = CpChildA(main_path=data_path, img_size=self.opt.model['input_size'],
                                     transform=test_transform, mode='test')
        else:
            raise Exception("Invalid dataset: {}".format(self.opt.dataset))
        self.test_loader = DataLoader(self.test_set, batch_size=self._test_batch_size(), shuffle=False,
                                      **self._loader_kwargs())
        print("=> Set test dataset: {} | Input size: {} | Batch size: {}".format(self.opt.dataset,
                                                                                 self.opt.model['input_size'], self._test_batch_size()))

    def save_checkpoint(self):
        torch.save(self.net.state_dict(), os.path.join(self.opt.train['save_dir'], "checkpoints", "model.pt"))

    def load_checkpoint(self):
        model_path = os.path.join(self.opt.train['save_dir'], "checkpoints", "model.pt")
        self.net.load_state_dict(torch.load(model_path, map_location=torch.device("cuda:{}".format(self.opt.gpu))))
        print("=> Load model from {}".format(model_path))

    def run_eval(self):
        results = self.evaluate()
        metrics_save_path = os.path.join(self.opt.train['save_dir'], "metrics.txt")
        with open(metrics_save_path, "w") as f:
            for key, value in results.items():
                f.write(str(key) + ": " + str(value) + "\n")
                print(key + ": {:.4f}".format(value))

    def evaluate(self) -> dict:
        pass
