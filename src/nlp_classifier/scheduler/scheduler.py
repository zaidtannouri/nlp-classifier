import torch

class SchedulerGroup:
    def __init__(self, schedulers):
        self.schedulers = [
            scheduler for scheduler in schedulers
            if scheduler is not None
        ]

    def step(self, metric=None):
        for scheduler in self.schedulers:
            if isinstance(
                scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(metric)
            else:
                scheduler.step()

    def state_dict(self):
        return {
            f"scheduler_{i}": scheduler.state_dict()
            for i, scheduler in enumerate(self.schedulers)
        }

    def load_state_dict(self, state_dict):
        for i, scheduler in enumerate(self.schedulers):
            scheduler.load_state_dict(
                state_dict[f"scheduler_{i}"]
            )
