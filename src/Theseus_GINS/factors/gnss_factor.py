import torch
import theseus as th
import numpy as np
from common.mTypes import GNSS


def huberize(cost_function: th.CostFunction, radius: float = 1.0) -> th.RobustCostFunction:
    tensor = next(cost_function.optim_vars).tensor
    log_radius = th.Vector(
        tensor=torch.log(torch.tensor([[radius]], dtype=tensor.dtype, device=tensor.device)),
        name=f"{cost_function.name}_log_huber_radius",
    )
    return th.RobustCostFunction(
        cost_function,
        th.HuberLoss,
        log_radius,
        name=f"robust_{cost_function.name}",
    )


class GnssFactor(th.AutoDiffCostFunction):
    def __init__(
        self,
        name: str,
        p_var: th.Vector,
        q_var: th.SO3,
        gnss: GNSS,
        lever: np.ndarray,
        dtype=torch.float32,
        device='cpu',
    ):

        self.p_var_ = p_var
        self.q_var_ = q_var
        self.lever_ = torch.as_tensor(lever, dtype=dtype, device=device).view(1, 3)  # (1,3)
        self.gnss_xyz = torch.as_tensor(gnss.xyz, dtype=dtype, device=device).view(1, 3)

        # C++ GnssFactor:
        #   error = p + q.toRotationMatrix() * lever - gnss.xyz
        # Position and attitude are split to match C++ PoseManifold:
        #   p_plus = p + dp, q_plus = q * Exp(dtheta)
        def error_fn(optim_vars, aux_vars=None):
            p_val, q_val = optim_vars
            p = p_val.tensor
            R = q_val.to_matrix()
            lever = self.lever_.expand(p.shape[0], 3)
            lever_trans = torch.bmm(R, lever.unsqueeze(-1)).squeeze(-1)
            pred = p + lever_trans
            return pred - self.gnss_xyz.expand_as(pred)

        cost_weight = th.ScaleCostWeight(torch.tensor(1.0, dtype=dtype, device=device))

        super().__init__(
            optim_vars=[self.p_var_, self.q_var_],
            dim=3,
            err_fn=error_fn,
            cost_weight=cost_weight,
            name=name,
        )
