"""Training utilities."""

import os


class EarlyStopping:
    """
    Early stop on validation loss and keep the test accuracy at the best
    validation checkpoint.
    """

    def __init__(self, patience: int = 100, delta: float = 0.0,
                 path: str = "checkpoint.pt"):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_val_acc = 0.0
        self.best_test_acc = 0.0
        self.val_loss_min = float("inf")

    @staticmethod
    def _to_float(value) -> float:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "item"):
            return float(value.item())
        return float(value)

    def __call__(self, val_loss, val_acc, test_acc, model) -> None:
        val_loss = self._to_float(val_loss)
        val_acc = self._to_float(val_acc)
        test_acc = self._to_float(test_acc)
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(val_loss, val_acc, test_acc, model)
            return

        if score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return

        self.best_score = score
        self.counter = 0
        self._save_checkpoint(val_loss, val_acc, test_acc, model)

    def _save_checkpoint(self, val_loss: float, val_acc: float,
                         test_acc: float, model) -> None:
        import torch

        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss
        self.best_val_acc = val_acc
        self.best_test_acc = test_acc


__all__ = ["EarlyStopping"]
