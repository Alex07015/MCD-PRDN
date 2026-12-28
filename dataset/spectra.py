from pathlib import Path

import torch
from torch.utils.data import Dataset


class TestDataset(Dataset):
    def __init__(self, task, directory=Path(__file__).resolve().parents[1] / "test_data"):
        if task not in ("denoise", "dewax"):
            raise ValueError("task must be denoise or dewax")
        self.task_id = int(task == "dewax")
        data = torch.load(Path(directory) / f"{task}.pt", map_location="cpu", weights_only=True)
        self.clean = data["gt_spec"]
        self.observed = data["env_spec"]
        self.indices = data["path"]
        if (self.clean.ndim != 2 or self.clean.shape != self.observed.shape
                or self.indices.shape != (len(self.clean),)):
            raise ValueError("Invalid paired test tensors")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return {"gt_spec": self.clean[index], "env_spec": self.observed[index],
                "path": int(self.indices[index]), "type": self.task_id}
