import numpy as np
import torch
import theseus as th


def pose_tensor_from_p_q(p: th.Vector, q: th.SO3) -> torch.Tensor:
    """Build a batched [R | p] tensor from split position and attitude variables."""
    return torch.cat([q.tensor, p.tensor.unsqueeze(-1)], dim=-1)


class IntegrationState:
    def __init__(self, name_prefix="state0", dtype=torch.float32):
        self.time: float = 0.0

        # Match the C++ PoseManifold:
        #   p_plus = p + dp              (global additive position)
        #   q_plus = q * Exp(dtheta)     (right attitude perturbation)
        # Theseus SO3.retract() is also right perturbation, while SE3.retract()
        # would couple translation with rotation. Therefore the optimizer state
        # is split as p, q, and mix instead of one SE3 pose variable.
        self.p = th.Vector(3, name=f"{name_prefix}_p", dtype=dtype)
        self.q = th.SO3(name=f"{name_prefix}_q", dtype=dtype)
        self.v = th.Vector(3, name=f"{name_prefix}_v", dtype=dtype)

        self.bg = th.Vector(3, name=f"{name_prefix}_bg", dtype=dtype)
        self.ba = th.Vector(3, name=f"{name_prefix}_ba", dtype=dtype)


class IntegrationStateData:
    def __init__(self, idx=0, state: IntegrationState = None, dtype=torch.float32):
        assert state is not None, "IntegrationStateData 必须传入一个 state 来初始化"

        self.time = state.time
        self.dtype = dtype
        self.idx = idx

        self.p = th.Vector(
            tensor=state.p.tensor.clone().detach(),
            name=f"p_{idx}",
            dtype=dtype,
        )
        self.q = th.SO3(
            tensor=th.SO3.normalize(state.q.tensor.clone().detach()),
            name=f"q_{idx}",
            dtype=dtype,
        )

        mix_tensor = torch.cat([
            state.v.tensor,
            state.bg.tensor,
            state.ba.tensor
        ], dim=1).clone().detach()  # (1,9)

        self.mix = th.Vector(tensor=mix_tensor, name=f"mix_{idx}", dtype=dtype)

        # Compatibility only. C++ uses split p + right-SO3, not SE3's coupled
        # tangent. New factors should consume self.p and self.q directly.
        self.pose = th.SE3(
            tensor=self.pose_tensor().clone().detach(),
            name=f"pose_{idx}",
            dtype=dtype,
        )

    def pose_tensor(self) -> torch.Tensor:
        return pose_tensor_from_p_q(self.p, self.q)

    def sync_legacy_pose(self) -> None:
        self.pose.update(self.pose_tensor().clone().detach())

    def update_from_state(self, state: IntegrationState) -> None:
        self.time = state.time
        self.p.update(state.p.tensor.clone().detach())
        self.q.update(th.SO3.normalize(state.q.tensor.clone().detach()))
        self.mix.update(torch.cat([
            state.v.tensor,
            state.bg.tensor,
            state.ba.tensor,
        ], dim=1).clone().detach())
        self.sync_legacy_pose()

    def to_state(self, name_prefix: str = "state", detach: bool = True) -> IntegrationState:
        state = IntegrationState(name_prefix=name_prefix, dtype=self.dtype)
        state.time = self.time

        p_tensor = self.p.tensor
        q_tensor = th.SO3.normalize(self.q.tensor)
        mix_tensor = self.mix.tensor
        if detach:
            p_tensor = p_tensor.clone().detach()
            q_tensor = q_tensor.clone().detach()
            mix_tensor = mix_tensor.clone().detach()

        state.p.update(p_tensor)
        state.q.update(q_tensor)
        state.v.update(mix_tensor[:, 0:3])
        state.bg.update(mix_tensor[:, 3:6])
        state.ba.update(mix_tensor[:, 6:9])
        return state

    def update_from_optimized_tensors(self, optimized_vars: dict) -> None:
        if self.p.name in optimized_vars:
            self.p.update(optimized_vars[self.p.name].clone().detach())
        if self.q.name in optimized_vars:
            self.q.update(th.SO3.normalize(optimized_vars[self.q.name].clone().detach()))
        if self.mix.name in optimized_vars:
            self.mix.update(optimized_vars[self.mix.name].clone().detach())
        self.sync_legacy_pose()


class IntegrationParameters:
    def __init__(self):
        # IMU 噪声参数
        self.acc_vrw: float = 0.0       # m / s^1.5
        self.gyr_arw: float = 0.0       # rad / s^0.5
        self.gyr_bias_std: float = 0.0  # rad / s
        self.acc_bias_std: float = 0.0  # m / s^2
        self.gyr_scale_std: float = 0.0
        self.acc_scale_std: float = 0.0
        self.corr_time: float = 0.0     # s

        self.gravity: float = 9.7803267715    # 默认当地重力

        self.station = np.zeros(3)  # 站心坐标系原点
