"""dataset.py — PyTorch Dataset wrapping positive (user, item) interaction pairs."""
import numpy as np
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    """Yields positive (user_idx, item_idx) pairs only. Negatives are NOT
    sampled here — training uses in-batch negatives instead (see train.py's
    in_batch_softmax_loss), so every other item in a batch automatically
    serves as a negative for every user in that batch."""

    def __init__(self, user_idx_array, item_idx_array):
        self.users = np.asarray(user_idx_array, dtype=np.int64)
        self.items = np.asarray(item_idx_array, dtype=np.int64)
        assert len(self.users) == len(self.items), "users/items length mismatch"

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return int(self.users[idx]), int(self.items[idx])
