import math
import torch


class EarlyStopping:
    def __init__(self, patience=None, min_delta=0.0):
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("patience must be null or a positive integer")
        if min_delta < 0:
            raise ValueError("min_delta must be nonnegative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.wait = 0

    def __call__(self, loss, epoch, model, optimizer, config, path):
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.wait = 0
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            iter_num=epoch, config=config, best_loss=loss), path)
        else:
            self.wait += 1
        return self.patience is not None and self.wait >= self.patience
