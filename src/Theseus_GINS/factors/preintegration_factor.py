import torch
import theseus as th
from factors.preintegration_normal import PreintegrationNormal

class PreintegrationFactor(th.AutoDiffCostFunction):
    def __init__(self,
                 name: str,
                 p0: th.Vector,
                 q0: th.SO3,
                 mix0: th.Vector,
                 p1: th.Vector,
                 q1: th.SO3,
                 mix1: th.Vector,
                 preintegration: PreintegrationNormal):
        """
        预积分因子 (IMU) — 使用 Theseus AutoDiffCostFunction
        :param p0: 前一时刻位置，C++ 对应全局加法扰动 p + dp
        :param q0: 前一时刻姿态，Theseus SO3 默认右扰动 q * Exp(dtheta)
        :param mix0: 前一时刻其他状态 (速度、bias等打包成 Vector)
        :param p1: 当前时刻位置
        :param q1: 当前时刻姿态
        :param mix1: 当前时刻其他状态
        :param preintegration: 预积分对象 (负责构造 state 和计算残差)
        """

        self.p0 = p0
        self.q0 = q0
        self.mix0 = mix0
        self.p1 = p1
        self.q1 = q1
        self.mix1 = mix1
        self.preintegration = preintegration

        def _as_tensor(x):
            return x.tensor if hasattr(x, "tensor") else x

        # 定义残差函数
        def error_fn(optim_vars, aux_vars=None):
            # 取出变量的当前值
            p0_val, q0_val, mix0_val, p1_val, q1_val, mix1_val = optim_vars

            return self.preintegration.evaluate_split(
                _as_tensor(p0_val),
                _as_tensor(q0_val),
                _as_tensor(mix0_val),
                _as_tensor(p1_val),
                _as_tensor(q1_val),
                _as_tensor(mix1_val),
            )

        # Cost weight：先用单位权重 (15维)，也可以换成协方差逆的对角阵
        # NUM_STATE = 15  # [p(3) v(3) q(3) bg(3) ba(3)]
        cost_weight = th.DiagonalCostWeight(
            torch.ones(1, 15, dtype=p0.tensor.dtype, device=p0.tensor.device)
        )

        super().__init__(
            name=name,
            optim_vars=[p0, q0, mix0, p1, q1, mix1],
            dim=15,
            err_fn=error_fn,
            cost_weight=cost_weight,
        )
