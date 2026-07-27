import argparse
import yaml
import os
from train_utils import get_logger

def get_parser(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser = argparse.ArgumentParser()
    parser.add_argument('--conf', type=str, default='config/diffusion.yaml', help='Configuration yaml file')
    parser.add_argument('--seed', type=int, default=42, help='random seed for training')
    parser.add_argument('--save',type=bool,required=False,default=True, help='if set true, save the best model')
    parser.add_argument('--pretrained',type=bool,required=False,default=False,help='whether to use pretrained model for training')
    parser.add_argument('--dtype',type=str,default='float32',help='data type for training')
    parser.add_argument('--device',type=str,required=False,default='cuda:0',help="Use CPU or GPU for training")
    parser.add_argument('--gpu',type=str,required=False,default='0',help='id of gpu device(s) to be used')
    parser.add_argument('--model',type=str,default='unet_conditional',help='training mode name')
    parser.add_argument('--dp',type=str,default=False,help='dp for training')
    parser.add_argument('--dataset',type=str,default='multitask',help='dataset for training')
    return parser


def parse_args():
    parser = get_parser()
    args = parser.parse_args()
    return args


def load_config(args):
    # load config file into dict() format
    with open(args.conf, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def set_folders(config):
    # If output_dir accidentally starts with '/', treat it as relative so that
    # os.path.join('exp', ...) does not silently drop the 'exp/' prefix.
    output_dir = config['output_dir'].lstrip('/')
    exp_root = os.path.join('exp', output_dir)
    ckpt_root = os.path.join(exp_root, 'checkpoints')
    ckpt_type = os.path.join(ckpt_root, config['type'])
    for d in (exp_root, ckpt_root, ckpt_type):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(exp_root, config['save_config_name']), 'w') as f:
        yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True)

def logger(config):
    output_dir = config['output_dir'].lstrip('/')
    file_name = os.path.join('exp', output_dir, '{}.log'.format(config['type']))
    base_logger = get_logger(file_name, config['log_title'])
    return base_logger