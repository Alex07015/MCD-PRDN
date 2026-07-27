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

class MultiTaskDatasetVal_denoise(tud.Dataset):

    def __init__(self,dict_size,snr,signal_length,data_type = 'IR'):
        super(MultiTaskDatasetVal_denoise, self).__init__()
        self.signal_length = signal_length
        if data_type == 'IR':
            self.load_ir_data()
        self.dict_size = dict_size
        self.snr = snr

    def load_ir_data(self):
        # tissue (paraffin-free) spectra used as ground truth
        val_root = os.path.join(current_dir, "..", "train_data", "val")
        bg_root = os.path.join(current_dir, "..", "data")
        self.file_list = [
            os.path.join(val_root, "pt_data81rb_val.pt"),
        ]
        self.spectra_data = []
        self.background_list_raw = torch.load(os.path.join(bg_root, "pt_data81_bg.pt"))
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

    def __len__(self):
        return self.spectra_data.shape[0]

    def __getitem__(self, index):
        mix_spectra = self.spectra_data[index,:].squeeze(0)
        # SNR 越高 → 噪声越小, SNR 越低 → 噪声越大
        snr = self.snr+torch.randn(1).item()*5
        noise_AMP = mix_spectra.max() * math.exp(-snr/20)
        noise = torch.randn_like(mix_spectra) * noise_AMP
        mix_spectra_bg = mix_spectra + noise
        spec = {
            'gt_spec': mix_spectra,
            'env_spec': mix_spectra_bg,
            'path': index
        }
        return spec