import numpy as np
import torch
import theseus as th
import matplotlib.pyplot as plt

device = "cpu"
dtype = torch.float32
class ObservationFactor(th.AutoDiffCostFunction):
    def __init__(self, name: str, pos_var: th.Point3, obs: torch.Tensor, sigma: float):
        self.pos_var = pos_var
        self.obs = obs.view(1, 3)  # ✅ 保证是 (1,3)

        def error_fn(optim_vars, aux_vars=None):
            pos_val = optim_vars[0]        # Point3
            residual = pos_val.tensor - self.obs
            return residual.view(1, 3)     # ✅ 强制成 (1,3)

        cost_weight = th.ScaleCostWeight(1.0 / (sigma**2))
        super().__init__(
            name=name,
            optim_vars=[self.pos_var],
            dim=3,
            err_fn=error_fn,
            cost_weight=cost_weight,
        )


class MotionModelFactor(th.AutoDiffCostFunction):
    def __init__(self, name: str, pos1: th.Point3, pos2: th.Point3, pos3: th.Point3, weight: float):
        
        def error_fn(optim_vars, aux_vars=None):
            p1, p2, p3 = optim_vars
            # Constant velocity model: p2 - p1 = p3 - p2  =>  p1 - 2*p2 + p3 = 0
            residual = p1.tensor - 2 * p2.tensor + p3.tensor
            return residual.view(1, 3)

        cost_weight = th.ScaleCostWeight(weight)
        super().__init__(
            name=name,
            optim_vars=[pos1, pos2, pos3],
            dim=3,
            err_fn=error_fn,
            cost_weight=cost_weight,
        )


if __name__ == "__main__":
    # --------------------------
    # 数据构造
    # --------------------------
    rng = np.random.default_rng(42)
    T = 10.0
    n = 1000
    t = np.linspace(0, T, n)

    # ground truth
    x_true = 0.8 * t + 0.6 * np.sin(1.2 * t)
    y_true = 0.8 * np.sin(t) + 0.3 * np.sin(3 * t)
    z_true = np.zeros_like(x_true)

    # noisy trajectory
    noise_std_xy = 0.1
    x_noisy = x_true + rng.normal(0, noise_std_xy, size=n)
    y_noisy = y_true + rng.normal(0, noise_std_xy, size=n)
    z_noisy = z_true + rng.normal(0, noise_std_xy, size=n)

    # sparse observations
    obs_step = 50
    obs_idx = np.arange(0, n, obs_step)
    x_obs = x_true[obs_idx]
    y_obs = y_true[obs_idx]
    z_obs = z_true[obs_idx]

    # --------------------------
    # Theseus 变量
    # --------------------------
    pos_vars = []
    for i in range(n):
        p0 = torch.tensor([[x_noisy[i], y_noisy[i], z_noisy[i]]], dtype=dtype, device=device)  # (1,3)
        pos_vars.append(th.Point3(name=f"p_{i}", tensor=p0))


    # --------------------------
    # 构建 Objective
    # --------------------------
    objective = th.Objective(dtype=dtype)

    # 加入观测因子
    for j, idx in enumerate(obs_idx):
        p_obs = torch.tensor([[x_obs[j], y_obs[j], z_obs[j]]], dtype=dtype, device=device)  # (1,3)
        objective.add(ObservationFactor(f"obs_{idx}", pos_vars[idx], p_obs, sigma=0.01))

    # 加入运动模型因子
    motion_model_weight = 100.0
    for i in range(1, n - 1):
        objective.add(
            MotionModelFactor(
                f"motion_{i}",
                pos_vars[i - 1],
                pos_vars[i],
                pos_vars[i + 1],
                weight=motion_model_weight,
            )
        )

    # --------------------------
    # 优化器
    # --------------------------
    optimizer = th.LevenbergMarquardt(
        objective,
        max_iterations=10,
        step_size=1.0,
    )

    layer = th.TheseusLayer(optimizer)

    inputs = {pv.name: pv.tensor.clone() for pv in pos_vars}
    optimized_vars, info = layer.forward(inputs, optimizer_kwargs={"verbose": True})

    # --------------------------
    # 结果提取
    # --------------------------
    x_opt = np.zeros(n, dtype=np.float32)
    y_opt = np.zeros(n, dtype=np.float32)
    z_opt = np.zeros(n, dtype=np.float32)
    for i in range(n):
        p_opt: torch.Tensor = optimized_vars[pos_vars[i].name]
        x_opt[i], y_opt[i], z_opt[i] = p_opt[0].cpu().numpy()

    # RMSE 评估
    rmse_noisy = np.sqrt(np.mean((x_noisy - x_true) ** 2 + (y_noisy - y_true) ** 2))
    rmse_opt = np.sqrt(np.mean((x_opt - x_true) ** 2 + (y_opt - y_true) ** 2))
    print(f"RMSE noisy: {rmse_noisy:.4f} | RMSE optimized: {rmse_opt:.4f}")

    plt.figure()
    plt.plot(x_true, y_true, 'k-', label='Ground Truth', linewidth=2)
    plt.plot(x_noisy, y_noisy, 'r.', label='Noisy Measurements', markersize=2)
    plt.plot(x_opt, y_opt, 'b-', label='Optimized', linewidth=2)
    plt.scatter(x_obs, y_obs, c='g', marker='x', label='Observations', s=50)
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Theseus Optimization Demo')
    plt.axis('equal')
    plt.grid()
    plt.show()

