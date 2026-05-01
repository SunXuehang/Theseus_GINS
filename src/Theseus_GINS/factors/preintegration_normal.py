import numpy as np
from scipy.spatial.transform import Rotation
import torch
import theseus as th
import copy
import os

from factors.integration_state import IntegrationParameters, IntegrationState
from common.rotation import skew_symmetric, quaternion_left, quaternion_right
from common.mTypes import IMU

class PreintegrationNormal:
    # ---- 常量定义（沿用 Base/Normal 的设置） ----
    NUM_POSE = 7
    IMU_GRY_BIAS_STD = 7200 / 3600.0 * np.pi / 180.0
    IMU_ACC_BIAS_STD = 2.0e4 * 1.0e-5

    NUM_STATE = 15       # [p(3) v(3) q(3) bg(3) ba(3)]
    NUM_MIX   = 9        # [v(3) bg(3) ba(3)]
    NUM_NOISE = 12       # [wg(3) wa(3) bg_rw(3) ba_rw(3)]

    # ---- 初始化 / 基础容器 ----
    def __init__(self, parameters: IntegrationParameters, imu0: IMU, state: IntegrationState, dtype=torch.float32, device='cpu'):
        self.parameters = parameters
        self.current_state = state
        self.dtype = dtype
        self.device = device
        self.delta_state = IntegrationState(name_prefix="delta", dtype=self.dtype)  # 积分增量

        self.imu_buffer = [imu0]
        self.delta_time = 0.0
        self.start_time = imu0.time
        self.end_time = imu0.time
        self.gravity = np.array(
            [0.0, 0.0, float(parameters.gravity)],
            dtype=(np.float64 if dtype == torch.float64 else np.float32),
        )

        self.jacobian = None
        self.covariance = None
        self.noise = None
        self.sqrt_information = None

        self.corrected_q = None
        self.corrected_p = None
        self.corrected_v = None

        # 对应原 Normal.__init__
        self.resetState(self.current_state, self.NUM_STATE)
        self.setNoiseMatrix()

    # ---- IMU 输入与再积分 ----
    def addNewImu(self, imu: IMU):
        self.imu_buffer.append(imu)
        self.integrationProcess(len(self.imu_buffer) - 1)
        
    # ---- 单步积分驱动：补偿 + 积分 + 协方差传播 ----
    def integrationProcess(self, index):
        imu_pre = self.compensationBias(self.imu_buffer[index - 1])
        imu_cur = self.compensationBias(self.imu_buffer[index])
        self.integration(imu_pre, imu_cur)
        self.updateJacobianAndCovariance(imu_pre, imu_cur)

        # print(f"self.cov = {self.covariance}")
        # print(f"imu_cur.time = {imu_cur.time}, acc = {imu_cur.acc}")
        # print(f"imu_pre.time = {imu_pre.time}, acc = {imu_pre.acc}")

        pass
    
    # ---- bias/scale 补偿 ----
    def compensationBias(self, imu: IMU):
        imu_corr = copy.deepcopy(imu)

        # 提取 bias 为 numpy
        bg = self.delta_state.bg.tensor.detach().cpu().numpy().reshape(3)
        ba = self.delta_state.ba.tensor.detach().cpu().numpy().reshape(3)
        imu_corr.gyr = imu.gyr - bg
        imu_corr.acc = imu.acc - ba
        return imu_corr
        
    def currentState(self):
        return copy.deepcopy(self.current_state)

    def endTime(self):
        return self.end_time

    # ---- 离散积分（状态与增量同步推进） ----
    def integration(self, imu_pre: IMU, imu_cur: IMU):
        dt = imu_cur.dt
        self.delta_time += dt
        self.end_time = imu_cur.time
        self.current_state.time = imu_cur.time

        # 速度增量
        dvfb = (imu_cur.acc + imu_pre.acc) * dt / 2.0
        dvel = self.current_state.q.to_matrix().squeeze(0) @ dvfb - self.gravity * dt

        # print(f"current_state_.q.toRotationMatrix(): {self.current_state.q.to_matrix().squeeze(0)}")

        # 位置更新
        new_p = self.current_state.p.tensor + dt * self.current_state.v.tensor + 0.5 * dt * dvel
        self.current_state.p.update(new_p)
        # 速度更新
        new_v = self.current_state.v.tensor + dvel
        self.current_state.v.update(new_v)
        # 姿态更新
        dtheta = (imu_cur.gyr + imu_pre.gyr) * dt / 2
        dq_matrix = Rotation.from_rotvec(dtheta).as_matrix()
        dq_matrix_torch = torch.tensor(dq_matrix, dtype=self.dtype, device=self.device).unsqueeze(0)  # (1,3,3)
        curr_matrix = self.current_state.q.to_matrix()  # (1,3,3)
        new_matrix = torch.bmm(curr_matrix, dq_matrix_torch)  # (1,3,3)
        self.current_state.q.update(new_matrix)

        # ---- delta_state ----
        dvel_delta = self.delta_state.q.to_matrix() @ dvfb
        new_dp = self.delta_state.p.tensor + dt * self.delta_state.v.tensor + 0.5 * dt * dvel_delta
        self.delta_state.p.update(new_dp)
        new_dv = self.delta_state.v.tensor + dvel_delta
        self.delta_state.v.update(new_dv)
        delta_matrix = self.delta_state.q.to_matrix()  # (1,3,3)
        new_delta_matrix = torch.bmm(delta_matrix, dq_matrix_torch)
        self.delta_state.q.update(new_delta_matrix)

        # torch.set_printoptions(precision=5, sci_mode=False)
        # print(f"delta_state_.q.toRotationMatrix(): \n {self.delta_state.q.to_matrix().squeeze(0)}")

        debug_file = os.environ.get("OB_GINS_DEBUG_FILE")
        if debug_file:
            with open(debug_file, "a") as f:
                np.savetxt(f, self.delta_state.p.tensor.cpu().numpy().reshape(1, 3))

        # print(f"state_curr.time = {self.current_state.time}")
        # print(f"state_curr.p = {self.current_state.p.tensor}")
        # print(f"state_curr.q matrix = {self.current_state.q.tensor}")
        # print(f"state_curr.v = {self.current_state.v.tensor}")
        # print(f"state_curr.bg = {self.current_state.bg.tensor}")
        # print(f"state_curr.ba = {self.current_state.ba.tensor}")

        pass


    def evaluate_split(
            self,
            p0_val: torch.Tensor,
            q0_val: torch.Tensor,
            mix0_val: torch.Tensor,
            p1_val: torch.Tensor,
            q1_val: torch.Tensor,
            mix1_val: torch.Tensor,
    ) -> torch.Tensor:
        return self._evaluate_components(p0_val, q0_val, mix0_val, p1_val, q1_val, mix1_val)

    # Legacy SE3-compatible entry point. New factors should call evaluate_split()
    # because C++ uses p + dp for position and q * Exp(dtheta) for attitude.
    def evaluate(self,
                 pose0_val: torch.Tensor,  # (B,3,4)
                 mix0_val: torch.Tensor,  # (B,9) [v(3), bg(3), ba(3)]
                 pose1_val: torch.Tensor,  # (B,3,4)
                 mix1_val: torch.Tensor  # (B,9)
                 ) -> torch.Tensor:
        return self._evaluate_components(
            pose0_val[:, :, 3],
            pose0_val[:, :, :3],
            mix0_val,
            pose1_val[:, :, 3],
            pose1_val[:, :, :3],
            mix1_val,
        )

    def _evaluate_components(
            self,
            p0: torch.Tensor,
            R0: torch.Tensor,
            mix0_val: torch.Tensor,
            p1: torch.Tensor,
            R1: torch.Tensor,
            mix1_val: torch.Tensor,
    ) -> torch.Tensor:
        B = p0.shape[0]

        # --- 信息矩阵 & sqrt_info ---
        # sqrt_info 满足 sqrt_info.T @ sqrt_info = cov^{-1}
        cov = torch.from_numpy(self.covariance).to(device=self.device, dtype=self.dtype)
        cov = 0.5 * (cov + cov.T)
        eps = 1e-12 if self.dtype == torch.float64 else 1e-8
        I = torch.eye(cov.shape[0], device=self.device, dtype=self.dtype)
        L = torch.linalg.cholesky(cov + eps * I)
        sqrt_info = torch.linalg.solve(L, I)  # L^{-1}

        # print(f"covariance = {cov_inv}")
        # print(f"covariance.det {torch.linalg.det(cov).item()}")
        #
        # print(f"state0.pos={pose0_val[0, :, 3]}")
        # print(f"state0.v={mix0_val[0, 0:3]}")
        # print(f"state0.rot=\n{pose0_val[0, :, :3]}")
        #
        # print(f"state1.pos={pose1_val[0, :, 3]}")
        # print(f"state1.v={mix1_val[0, 0:3]}")
        # print(f"state1.rot=\n{pose1_val[0, :, :3]}")

        # # 🔍 Debug 打印数值
        # sym_diff = torch.norm(cov - cov.T)
        # print(f"[Check] cov 对称性误差 = {sym_diff.item():.2e}")
        # eigvals = torch.linalg.eigvalsh(cov)  # 只返回实数特征值
        # print(f"[Check] cov 特征值 = {eigvals}")
        # print(f"[Check] 最小特征值 = {eigvals.min().item():.6e}")
        # cond_num = torch.linalg.cond(cov)
        # print(f"[Check] cov 条件数 = {cond_num.item():.2e}")

        # residual = torch.zeros((B, self.NUM_STATE), dtype=self.dtype, device=self.device)

        # --- 提取状态 ---
        so3_0 = th.SO3(name="so3_0", dtype=self.dtype)
        so3_0.update(R0)
        so3_1 = th.SO3(name="so3_1", dtype=self.dtype)
        so3_1.update(R1)
        v0, bg0, ba0 = mix0_val[:, 0:3], mix0_val[:, 3:6], mix0_val[:, 6:9]
        v1, bg1, ba1 = mix1_val[:, 0:3], mix1_val[:, 3:6], mix1_val[:, 6:9]

        # --- 提取雅可比块 (numpy -> torch 一次性搬到 GPU/正确 dtype) ---
        dp_dbg = torch.from_numpy(self.jacobian[0:3, 9:12]).to(device=self.device, dtype=self.dtype)  # (3,3)
        dp_dba = torch.from_numpy(self.jacobian[0:3, 12:15]).to(device=self.device, dtype=self.dtype)
        dv_dbg = torch.from_numpy(self.jacobian[3:6, 9:12]).to(device=self.device, dtype=self.dtype)
        dv_dba = torch.from_numpy(self.jacobian[3:6, 12:15]).to(device=self.device, dtype=self.dtype)
        dq_dbg = torch.from_numpy(self.jacobian[6:9, 9:12]).to(device=self.device, dtype=self.dtype)

        # --- bias 差值: (B,3)
        delta_bg = torch.as_tensor(self.delta_state.bg.tensor, device=self.device, dtype=self.dtype).view(1, 3)
        delta_ba = torch.as_tensor(self.delta_state.ba.tensor, device=self.device, dtype=self.dtype).view(1, 3)
        dbg = bg0 - delta_bg  # (B,3)
        dba = ba0 - delta_ba  # (B,3)

        # # 生成随机旋转（四元数）
        # random_quat = Rotation.random().as_quat()  # 返回 [x, y, z, w]
        # # 转换为 [w, x, y, z] 顺序（Theseus 的 SO3 默认是这个格式）
        # random_quat_theseus = torch.tensor(
        #     [random_quat[3], random_quat[0], random_quat[1], random_quat[2]],
        #     dtype=self.delta_state.q.tensor.dtype,
        #     device=self.delta_state.q.tensor.device
        # ).view(1, 4)
        # # 替换 self.delta_state.q
        # self.delta_state.q = th.SO3(quaternion=random_quat_theseus)
        #
        # print("initial:", random_quat_theseus)
        # print("extracted:", self.delta_state.q.to_quaternion())
        # def quat_equal_up_to_sign(q1, q2, tol=1e-6):
        #     return torch.allclose(q1, q2, atol=tol) or torch.allclose(q1, -q2, atol=tol)
        # equal = quat_equal_up_to_sign(random_quat_theseus, self.delta_state.q.to_quaternion())
        # print("旋转是否一致？", equal)

        # --- 修正后的预积分量: (B,3)
        delta_p = torch.as_tensor(self.delta_state.p.tensor, device=self.device, dtype=self.dtype).view(1, 3)
        delta_v = torch.as_tensor(self.delta_state.v.tensor, device=self.device, dtype=self.dtype).view(1, 3)
        delta_q_matrix = self.delta_state.q.to_matrix().to(device=self.device, dtype=self.dtype)

        torch.set_printoptions(precision=12, sci_mode=False)
        # print(f"delta_p.p = {self.delta_state.p.tensor}")
        # print(f"delta_v.v = {self.delta_state.v.tensor}")
        # print(f"delta_q_matrix = \n {delta_q_matrix}")

        # 按 batch 应用线性校正： (B,3) = (B,3) @ (3,3)^T
        def lin_apply(M3x3, Xb3):  # M: (3,3), X: (B,3)
            return Xb3 @ M3x3.T

        corrected_p = delta_p + lin_apply(dp_dba, dba) + lin_apply(dp_dbg, dbg)  # (B,3)
        corrected_v = delta_v + lin_apply(dv_dba, dba) + lin_apply(dv_dbg, dbg)  # (B,3)
        # corrected_q_matrix = delta_q_matrix @ rotvec2rotmat(dq_dbg @ dbg.T)
        # print(f"delta_q_matrix dtype: {delta_q_matrix.dtype}")
        # print(f"dq_dbg dtype: {dq_dbg.dtype}")
        # print(f"dbg dtype: {dbg.dtype}")
        #
        # print(f"rotvec2rotmat(dq_dbg @ dbg.T) dtype: {rotvec2rotmat(dq_dbg @ dbg.T).dtype}")
        #
        # print(f"delta_q_matrix = \n {delta_q_matrix}")
        # print(f"temp = \n {rotvec2rotmat(dq_dbg @ dbg.T)}")
        # print(f"corrected_q_matrix = \n {corrected_q_matrix}")

        # R0^{-1}
        R0_inv = R0.transpose(-1, -2)  # (B,3,3)

        gravity = torch.as_tensor(self.gravity, device=self.device, dtype=self.dtype)  # (3,)

        # --- 位置残差 ---
        res_p_body = p1 - p0 - v0 * self.delta_time - 0.5 * gravity * (self.delta_time ** 2)  # (B,3)
        res_p = torch.einsum('bij,bj->bi', R0_inv, res_p_body) - corrected_p  # (B,3)

        # --- 速度残差 ---
        res_v_body = v1 - v0 - gravity * self.delta_time  # (B,3)
        res_v = torch.einsum('bij,bj->bi', R0_inv, res_v_body) - corrected_v

        # --- 姿态残差：借助 Theseus 的 SO3 运算 ---
        # 对齐 SelfDiff 版本：corrected_q = delta_q ⊗ Exp(dq_dbg * dbg)
        # batch 形式：rotvec_corr = dbg @ dq_dbg^T  (B,3)
        rotvec_corr = dbg @ dq_dbg.T

        delta_q_matrix_batch = delta_q_matrix.expand(B, 3, 3)
        so3_delta = th.SO3(name="so3_delta", dtype=self.dtype)
        so3_delta.update(delta_q_matrix_batch)
        so3_corr = so3_delta.compose(th.SO3.exp_map(rotvec_corr))

        # print(f"so3_corr tensor = \n {so3_corr.to_matrix()}")
        # print(f"delta_q_matrix = \n {delta_q_matrix}")

        # C++: 2 * (corrected_q.inverse() * state0.q.inverse() * state1.q).vec()
        # Theseus quaternions are [w, x, y, z], so vec() is [:, 1:4].
        q_err = so3_corr.inverse().compose(so3_0.inverse()).compose(so3_1)
        res_rot = 2.0 * q_err.to_quaternion()[:, 1:4]

        # --- 姿态残差（另一种矩阵写法，等价） ---
        # mat_err = corrected_q_matrix.transpose(-1, -2).matmul(R0.transpose(-1, -2)).matmul(R1)
        # print(f"corrected_q_matrix = \n {corrected_q_matrix.transpose(-1, -2)}")
        # print(f"R0.transpose = \n {R0.transpose(-1, -2)}")
        # print(f"R1 = \n {R1}")
        # print(f"mat_err = \n {mat_err}")

        # rov_err = Rotation.from_matrix(mat_err.cpu().numpy()).as_rotvec()


        # --- bias 残差 ---
        res_bg = bg1 - bg0  # (B,3)
        res_ba = ba1 - ba0  # (B,3)

        # --- 拼接所有残差 (out-of-place) ---
        residual = torch.cat([res_p, res_v, res_rot, res_bg, res_ba], dim=1)  # (B,15)

        # print(f"res_p = {res_p}")
        # print(f"res_v = {res_v}")
        # print(f"res_rot = {res_rot}")
        # print(f"res_bg = {res_bg}")
        # print(f"res_ba = {res_ba}")
        #
        # print(f"residual = {residual}")

        # print(f"sqrt_info = \n")
        # for row in sqrt_info:
        #     print(" ".join(f"{val:3.3e}" for val in row))

        # mmat = torch.tensor([
        #     [2.06562, -1.15396e-06, -2.96823e-05, -1.03694, 6.50414e-07, 1.51301e-05, -0.00124299, 1.71159, -0.0945384,
        #      -4.60432e-05, 0.00820513, -0.00118295, -0.176086, -0.000138399, 6.40622e-06],
        #     [0., 2.06562, 3.9368e-05, 2.13018e-08, -1.03694, -2.08841e-05, -1.71173, -0.00130054, -0.0493606,
        #      -0.00821077, -4.7087e-05, -9.26322e-05, 0.000138549, -0.176086, 0.000161734],
        #     [0., 0., 2.06612, 1.02476e-08, -2.57315e-06, -1.0372, 0.0921707, 0.0496191, -7.85545e-05, 0.00109283,
        #      0.000132221, -4.09132e-06, -3.6342e-06, -0.00016699, -0.176135],
        #     [0., 0., 0., 0.598066, -1.47483e-06, -4.30763e-05, 0.00213227, -2.93313, 0.123596, 0.00039536, -0.49937,
        #      0.0175905, 0.300232, 0.000166139, 6.90803e-06],
        #     [0., 0., 0., 0., 0.598066, 5.01858e-05, 2.93331, 0.00222552, 0.0853742, 0.499386, 0.00040677, 0.014641,
        #      -0.000166885, 0.300232, -0.000160274],
        #     [0., 0., 0., 0., 0., 0.598799, -0.119689, -0.0858623, 0.000127957, -0.0171279, -0.0146834, 1.3984e-05,
        #      -2.86815e-05, 0.000185684, 0.3006],
        #     [0., 0., 0., 0., 0., 0., 34.3086, -1.26024e-06, -1.83407e-07, 17.2231, -0.0028122, 0.00333606, 1.51675e-19,
        #      -3.77655e-17, -8.08997e-19],
        #     [0., 0., 0., 0., 0., 0., 0., 34.3086, -3.76468e-08, 0.00280926, 17.2231, 0.0126516, -1.1326e-16,
        #      -5.76726e-20, -3.11847e-18],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 34.3086, -0.0033388, -0.0126508, 17.2231, 3.4411e-18, -3.03374e-19,
        #      1.24431e-20],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 0., 3493.44, 1.79744e-20, -3.9498e-20, -2.6865e-22, 2.0356e-20,
        #      2.3806e-21],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 3493.44, -9.53407e-20, 3.79628e-19, 1.05397e-23, 1.23944e-20],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 3493.44, -1.00167e-20, 6.97527e-21, -3.58435e-23],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 211.708, 1.67595e-21, 2.24053e-21],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 211.708, 2.18321e-21],
        #     [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 211.708],
        # ], dtype=torch.float64)
        #
        # diff_mat = sqrt_info - mmat
        # print(f"sqrt_info-mmat = \n")
        # for row in diff_mat:
        #     print(" ".join(f"{val:3.3e}" for val in row))
        # print(f"diff_mat det = {torch.linalg.det(diff_mat).item()}")

        # --- 信息矩阵加权 ---
        residual = torch.einsum('ij,bj->bi', sqrt_info.to(residual), residual)  # (B,15)

        # print(f"residual = {residual}")

        return residual

    # ---- 先验/误差维度（可选：若你还在用这些接口）----
    def imuErrorEvaluate(self, parameters, residuals):
        residuals[0:3] = np.array(parameters[0][3:6]) / self.IMU_GRY_BIAS_STD
        residuals[3:6] = np.array(parameters[0][6:9]) / self.IMU_ACC_BIAS_STD

    def imuErrorJacobian(self, jacobian_out):
        jaco = np.zeros((6, self.NUM_MIX))
        jaco[0, 3] = 1.0 / self.IMU_GRY_BIAS_STD
        jaco[1, 4] = 1.0 / self.IMU_GRY_BIAS_STD
        jaco[2, 5] = 1.0 / self.IMU_GRY_BIAS_STD
        jaco[3, 6] = 1.0 / self.IMU_ACC_BIAS_STD
        jaco[4, 7] = 1.0 / self.IMU_ACC_BIAS_STD
        jaco[5, 8] = 1.0 / self.IMU_ACC_BIAS_STD
        if jacobian_out is not None:
            jacobian_out[:] = jaco.flatten()

    # ---- 状态/协方差初始化 & 噪声 ----
    def resetState(self, state: IntegrationState, num=None):
        self.delta_time = 0.0

        # 初始化增量状态 (IntegrationState 形式)
        self.delta_state = IntegrationState(name_prefix="delta", dtype=self.dtype)

        # 重置 pose (平移置零，旋转单位)
        self.delta_state.p.update(torch.zeros((1, 3), dtype=self.dtype, device=self.device))
        # 单位四元数 [x, y, z, w] = [0, 0, 0, 1]
        identity_rotmat = torch.eye(3, dtype=self.dtype, device=self.device).unsqueeze(0)  # (1, 3, 3)
        self.delta_state.q.update(identity_rotmat)
        self.delta_state.v.update(torch.zeros((1, 3), dtype=self.dtype, device=self.device))

        # bias 从当前状态拷贝
        self.delta_state.bg.update(state.bg.tensor.clone().view(1, 3))
        self.delta_state.ba.update(state.ba.tensor.clone().view(1, 3))

        # 雅可比 & 协方差 (torch 形式)
        n = self.NUM_STATE if num is None else num
        self.jacobian = np.eye(n, dtype=np.float64)
        self.covariance = np.zeros((n, n), dtype=np.float64)
        # self.jacobian = torch.eye(n, dtype=self.dtype, device=self.device)
        # self.covariance = torch.zeros((n, n), dtype=self.dtype, device=self.device)

    def setNoiseMatrix(self):
        self.noise = np.eye(self.NUM_NOISE)
        self.noise[0:3, 0:3]     *= self.parameters.gyr_arw ** 2
        self.noise[3:6, 3:6]     *= self.parameters.acc_vrw ** 2
        self.noise[6:9, 6:9]     *= 2 * self.parameters.gyr_bias_std ** 2 / self.parameters.corr_time
        self.noise[9:12, 9:12]   *= 2 * self.parameters.acc_bias_std ** 2 / self.parameters.corr_time

    def updateJacobianAndCovariance(self, imu_pre: IMU, imu_cur: IMU):
        dt = imu_cur.dt
        phi = np.eye(self.NUM_STATE)

        acc_avg = (imu_pre.acc + imu_cur.acc) * dt / 2
        gyr_avg = (imu_pre.gyr + imu_cur.gyr) * dt / 2
        Rb2n = self.delta_state.q.to_matrix()  # torch.Size([1,3,3])
        Rb2n = Rb2n.squeeze(0).detach().cpu().numpy()  # numpy.ndarray, shape (3,3)

        phi[0:3, 3:6]    = np.eye(3) * dt
        phi[3:6, 6:9]    = -Rb2n @ skew_symmetric(acc_avg)
        phi[3:6, 12:15]  = -Rb2n * dt
        phi[6:9, 6:9]    = np.eye(3) - skew_symmetric(gyr_avg)
        phi[6:9, 9:12]   = -np.eye(3) * dt

        # bias 漂移一阶 Markov
        phi[9:12, 9:12]    *= (1 - dt / self.parameters.corr_time)
        phi[12:15, 12:15]  *= (1 - dt / self.parameters.corr_time)

        # print(f"phi = \n")
        # for row in phi:
        #     print(" ".join(f"{val:8.8f}" for val in row))

        # print(self.covariance)

        self.jacobian = phi @ self.jacobian

        # print(f"jacobian = \n")
        # for row in self.jacobian:
        #     print(" ".join(f"{val:3.3e}" for val in row))

        gt = np.zeros((self.NUM_STATE, self.NUM_NOISE))
        gt[3:6, 3:6]     = Rb2n         # 加计噪声到速度
        gt[6:9, 0:3]     = np.eye(3)    # 陀螺噪声到姿态
        gt[9:12, 6:9]    = np.eye(3)    # 陀螺 bias 随机游走
        gt[12:15, 9:12]  = np.eye(3)    # 加计 bias 随机游走

        Qk = 0.5 * dt * (phi @ gt @ self.noise @ gt.T + gt @ self.noise @ gt.T @ phi.T)

        # print(f"noise = \n")
        # for row in self.noise:
        #     print(" ".join(f"{val:3.3e}" for val in row))
        #
        # print(f"gt = \n")
        # for row in gt:
        #     print(" ".join(f"{val:3.3e}" for val in row))
        #
        # print(f"Qk = \n")
        # for row in Qk:
        #     print(" ".join(f"{val:3.3e}" for val in row))

        self.covariance = phi @ self.covariance @ phi.T + Qk
