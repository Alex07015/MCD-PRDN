# early_stopping.py
import numpy as np
import torch
import os
from datetime import datetime


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, delta=0, trace_func=print, best_loss=None, best_iter_num=None):
        self.best_loss = best_loss
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.best_iter_num = best_iter_num
        self.trace_func = trace_func

    def __call__(self, val_loss, model, iter_num, config , optimizer,random_seed, log):
        # Check if validation loss is nan
        if np.isnan(val_loss):
            self.trace_func("Validation loss is NaN. Ignoring this epoch.")
            return

        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_iter_num = iter_num
            self.save_checkpoint(val_loss, model, self.best_iter_num, optimizer, config,random_seed)
        elif val_loss < self.best_loss - self.delta:
            # Significant improvement detected
            self.best_loss = val_loss
            self.best_iter_num = iter_num
            self.save_checkpoint(val_loss, model, self.best_iter_num, optimizer, config,random_seed)
            msg = f'New best loss! Iteration {iter_num}. Best iteration: {self.best_iter_num}'
            log.info(msg)

    def save_checkpoint(self, best_loss, model, best_iter_num, model_optimizer, config, random_seed=None):
        '''Saves model when validation loss decreases.'''
        if best_iter_num > 0:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': model_optimizer.state_dict(),
                'iter_num': best_iter_num,
                'config': config,
                'best_loss': best_loss
            }
        output_dir = config['output_dir'].lstrip('/')
        save_dir = os.path.join('exp', output_dir, 'checkpoints', config['type'])
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'random_seed_{}.pt'.format(random_seed))
        torch.save(checkpoint, save_path)
        self.val_loss_min = best_loss