import matplotlib.pyplot as plt
import torch.utils.data as tud
import torch
import random
import math
import os
from pybaselines import Baseline, utils
import numpy as np
import sys
import os
# 获取当前代码文件绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 将需要导入模块代码文件相对于当前文件目录的绝对路径加入到sys.path中
sys.path.append(os.path.join(current_dir, ".."))

class MultiTaskDataset(tud.Dataset):

    def __init__(self,dict_size,snr,signal_length,data_type = 'IR'):
        super(MultiTaskDataset, self).__init__()
        self.signal_length = signal_length
        if data_type == 'IR':
            self.load_ir_data()
        self.dict_size = dict_size
        self.snr = snr

    def load_ir_data(self):
        # tissue (paraffin-free) spectra used as ground truth
        data_root = os.path.join(current_dir, "..", "train_data", "train")
        self.file_list = [
            os.path.join(data_root, "pt_data81rb.pt"),
            os.path.join(data_root, "pt_data82rb.pt"),
            os.path.join(data_root, "pt_data101rb.pt"),
        ]
        self.spectra_data = []
        self.background_list_raw = torch.load(os.path.join(data_root, "pt_data81_bg.pt"))
        self.background_list = []
        for file in self.file_list:
            data = torch.load(file)
            self.spectra_data.append(data)
        self.spectra_data = torch.cat(self.spectra_data, dim=1)
        self.background_list.append(self.background_list_raw)
        self.background = torch.cat(self.background_list, dim=1)
    
        # re length
        self.background = self.background.T.float()
        self.spectra_data = self.spectra_data.T.float()
        self.spectra_data = torch.nn.functional.interpolate(self.spectra_data.unsqueeze(0),
                                                            size=(self.signal_length), mode='linear').squeeze(0)
        self.background = torch.nn.functional.interpolate(self.background.unsqueeze(0),
                                                            size=(self.signal_length), mode='linear').squeeze(0)
        return


    def mix(self,task_type:str = 'denoise'):
        # random vector
        if_mix = random.randint(0,3)
        # if_mix = 1
        if if_mix == 0:

            intensity = torch.randn(self.spectra_data.shape[0]).abs()
            intensity = intensity / intensity.sum()
            mix_spectra = torch.mm(intensity.unsqueeze(0),self.spectra_data).squeeze(0)
            # mix_spectra = abs(mix_spectra) / abs(mix_spectra).max()
        else:
            select = torch.randint(0,self.spectra_data.shape[0],(1,))
            mix_spectra = self.spectra_data[select,:].squeeze(0)

            # print('select',select,mix_spectra.shape)
        # SNR 越高 → 噪声越小, SNR 越低 → 噪声越大
        snr = self.snr+torch.randn(1).item()*5
        noise_AMP = mix_spectra.max() * math.exp(-snr/20)
        noise = torch.randn_like(mix_spectra) * noise_AMP
        if task_type == 'denoise':
            mix_spectra_bg = mix_spectra + noise
            return mix_spectra,mix_spectra_bg

        elif task_type == 'background_removal':

            bg = self.background[torch.randint(0,self.background.shape[0],(1,))].squeeze(0)
            bg_max = bg.max()
            amp = torch.randn(1).abs()
            mix_spectra_bg=mix_spectra + bg * amp/bg_max
            return mix_spectra,mix_spectra_bg

    def __len__(self):
        return int((self.spectra_data.shape[0]*self.background.shape[0]) / 10)

    def __getitem__(self, index):
        type_code = random.randint(0,1)
        type_list = ['denoise','background_removal']
        mix_spectra,mix_spectra_bg = self.mix(type_list[type_code])
        spec = {
            'gt_spec': mix_spectra,
            'env_spec': mix_spectra_bg,
            'type': type_code,
            'path': index
        }
        # print(spec['gt_spec'].shape,spec['env_spec'].shape)
        return spec