import torch

class HybridOptimizer:
    def __init__(
        self,
        params,
        config,
    ):
        params = list(params)

        muon_params = []
        adamw_params = []

        for param in params:
            if not param.requires_grad:
                continue

            if param.ndim == 2:
                muon_params.append(param)
            else:
                adamw_params.append(param)

        if not muon_params and not adamw_params:
            raise ValueError("No trainable parameters found.")

        self.muon = (
            torch.optim.Muon(
                muon_params,
                lr=config.optimization.optimizer.muon.learning_rate,
                momentum=config.optimization.optimizer.muon.momentum,
                weight_decay=config.optimization.optimizer.muon.weight_decay,
            )
            if muon_params else None
        )

        self.adamw = (
            torch.optim.AdamW(
                adamw_params,
                lr=config.optimization.optimizer.adamw.learning_rate,
                weight_decay=config.optimization.optimizer.adamw.weight_decay,
                betas=config.optimization.optimizer.adamw.betas,
                eps=config.optimization.optimizer.adamw.eps,
                fused=config.optimization.optimizer.adamw.fused,
            )
            if adamw_params else None
        )

        if config.optimization.log_parameter_counts:
            self._log_optimizer_parameters(muon_params, adamw_params)


    @property
    def param_groups(self):
        groups = []

        if self.muon is not None:
            groups.extend(self.muon.param_groups)

        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)

        return groups

    def zero_grad(self, set_to_none=True):
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)

        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        if self.muon is not None:
            self.muon.step()

        if self.adamw is not None:
            self.adamw.step()

    def state_dict(self):
        return {
            "muon": self.muon.state_dict() if self.muon else None,
            "adamw": self.adamw.state_dict() if self.adamw else None,
        }

    def load_state_dict(self, state_dict):
        if self.muon is not None and state_dict["muon"] is not None:
            self.muon.load_state_dict(state_dict["muon"])

        if self.adamw is not None and state_dict["adamw"] is not None:
            self.adamw.load_state_dict(state_dict["adamw"])

    def _log_optimizer_parameters(self, muon_params, adamw_params):
        muon_count = sum(param.numel() for param in muon_params)
        adamw_count = sum(param.numel() for param in adamw_params)
        total_count = muon_count + adamw_count

        print("\nOptimizer Parameter Distribution")
        print("-" * 36)

        for name, count in [("Muon", muon_count), ("AdamW", adamw_count)]:
            percentage = count / total_count * 100 if total_count else 0

            print(f"{name:<8} {count:>15,} ({percentage:>6.2f}%)")

        print("-" * 36)
        print(f"{'Total':<8} {total_count:>15,}")
        print("-" * 36)
