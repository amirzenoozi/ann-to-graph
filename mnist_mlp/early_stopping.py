import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune


def remove_pruning(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if hasattr(module, 'weight_mask'):
                tprune.remove(module, 'weight')


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0, save_path='best_model.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.save_path = save_path

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)

    def save_checkpoint(self, model):
        """Save the model when validation loss decreases."""
        remove_pruning(model)
        torch.save(model.state_dict(), self.save_path)
