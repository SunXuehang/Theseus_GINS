import yaml
import numpy as np
import theseus as th
import torch
import copy
import os
import time
from pathlib import Path
from scipy.spatial.transform import Rotation
from theseus.geometry import SO3

from common.angle import D2R
from common.utils import readGNSSStartEndTime, isNeedInterpolation, imuInterpolation, writeNavResult
from common.fileio import GnssFileLoader, ImuFileLoader
from factors.integration_state import IntegrationParameters, IntegrationState, IntegrationStateData
from factors.preintegration_normal import PreintegrationNormal
from factors.gnss_factor import GnssFactor, huberize
from factors.preintegration_factor import PreintegrationFactor

INTEGRATION_LENGTH = 1.0
MINIMUM_INTERVAL = 0.001


def format_duration(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0.0:
        return "--:--"
    seconds = int(round(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class ProgressPrinter:
    def __init__(self, start_time, end_time, max_opt_nodes=0):
        self.enabled = os.environ.get("OB_GINS_PROGRESS", "1") != "0"
        self.interval_sec = float(os.environ.get("OB_GINS_PROGRESS_INTERVAL", "1.0"))
        self.bar_width = int(os.environ.get("OB_GINS_PROGRESS_WIDTH", "24"))
        self.start_time = float(start_time)
        self.end_time = float(end_time)
        self.duration = max(self.end_time - self.start_time, MINIMUM_INTERVAL)
        self.max_opt_nodes = int(max_opt_nodes)
        self.wall_start = time.time()
        self.last_wall = 0.0
        self.last_percent_bucket = -1

    def _fraction(self, current_time, opt_count):
        if self.max_opt_nodes > 0:
            return min(1.0, max(0.0, opt_count / self.max_opt_nodes))
        return min(1.0, max(0.0, (float(current_time) - self.start_time) / self.duration))

    def update(self, current_time, opt_count, window_nodes, gnss_count, last_err=None, force=False):
        if not self.enabled:
            return

        now = time.time()
        fraction = self._fraction(current_time, opt_count)
        percent = 100.0 * fraction
        percent_bucket = int(percent)
        if (
            not force
            and now - self.last_wall < self.interval_sec
            and percent_bucket == self.last_percent_bucket
        ):
            return

        self.last_wall = now
        self.last_percent_bucket = percent_bucket
        filled = int(round(self.bar_width * fraction))
        bar = "#" * filled + "-" * max(0, self.bar_width - filled)
        elapsed = now - self.wall_start
        eta = elapsed * (1.0 - fraction) / fraction if fraction > 1e-9 else float("inf")
        total_nodes = str(self.max_opt_nodes) if self.max_opt_nodes > 0 else "full"
        err_text = "nan" if last_err is None or not np.isfinite(last_err) else f"{last_err:.3e}"
        data_elapsed = max(0.0, float(current_time) - self.start_time)

        print(
            f"\r[PROGRESS] |{bar}| {percent:6.2f}% "
            f"opt={opt_count}/{total_nodes} "
            f"data={data_elapsed:.0f}/{self.duration:.0f}s sow={float(current_time):.0f} "
            f"window={window_nodes} gnss={gnss_count} "
            f"err={err_text} "
            f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}",
            end="",
            flush=True,
        )

    def finish(self, current_time, opt_count, window_nodes, gnss_count, last_err=None, status="done"):
        if not self.enabled:
            return
        if self.last_percent_bucket < 100:
            self.update(current_time, opt_count, window_nodes, gnss_count, last_err, force=True)
            print()
        else:
            print()
        print(f"[PROGRESS] {status}. elapsed={format_duration(time.time() - self.wall_start)}")


def find_repo_root() -> Path:
    path = Path(__file__).resolve()
    for parent in [path.parent, *path.parents]:
        if (parent / "dataset" / "ob_gins.yaml").exists():
            return parent
    raise FileNotFoundError("Failed to locate dataset/ob_gins.yaml from script path")


def add_initial_state_prior(objective, state_data, dtype, device, tag: str) -> None:
    p_weight = float(os.environ.get("OB_GINS_PRIOR_P_WEIGHT", "0.0"))
    q_weight = float(os.environ.get("OB_GINS_PRIOR_Q_WEIGHT", "0.0"))
    v_weight = float(os.environ.get("OB_GINS_PRIOR_V_WEIGHT", "0.0"))
    bg_weight = float(os.environ.get("OB_GINS_PRIOR_BG_WEIGHT", str(1.0 / PreintegrationNormal.IMU_GRY_BIAS_STD)))
    ba_weight = float(os.environ.get("OB_GINS_PRIOR_BA_WEIGHT", str(1.0 / PreintegrationNormal.IMU_ACC_BIAS_STD)))

    if p_weight > 0.0:
        target_p = th.Vector(
            tensor=state_data.p.tensor.clone().detach(),
            name=f"prior_p_target_{tag}",
            dtype=dtype,
        )
        objective.add(th.Difference(
            state_data.p,
            target_p,
            th.DiagonalCostWeight(p_weight * torch.ones(1, 3, dtype=dtype, device=device)),
            name=f"prior_p_{tag}",
        ))

    if q_weight > 0.0:
        target_q = th.SO3(
            tensor=state_data.q.tensor.clone().detach(),
            name=f"prior_q_target_{tag}",
            dtype=dtype,
        )
        objective.add(th.Difference(
            state_data.q,
            target_q,
            th.DiagonalCostWeight(q_weight * torch.ones(1, 3, dtype=dtype, device=device)),
            name=f"prior_q_{tag}",
        ))

    mix_weights = torch.tensor(
        [[v_weight, v_weight, v_weight, bg_weight, bg_weight, bg_weight, ba_weight, ba_weight, ba_weight]],
        dtype=dtype,
        device=device,
    )
    if torch.any(mix_weights > 0.0):
        target_mix = th.Vector(
            tensor=state_data.mix.tensor.clone().detach(),
            name=f"prior_mix_target_{tag}",
            dtype=dtype,
        )
        objective.add(th.Difference(
            state_data.mix,
            target_mix,
            th.DiagonalCostWeight(mix_weights),
            name=f"prior_mix_{tag}",
        ))

if __name__ == "__main__":
    repo_root = find_repo_root()
    debug_file = os.environ.get("OB_GINS_DEBUG_FILE")
    if debug_file:
        debug_path = Path(debug_file)
        if not debug_path.is_absolute():
            debug_path = repo_root / debug_path
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        os.environ["OB_GINS_DEBUG_FILE"] = str(debug_path)
        with open(debug_path, "w") as f:
            pass

    print("\nOB_GINS: An Optimization-Based GNSS/INS Integrated Navigation System\n\n")

    yaml_path = repo_root / "dataset" / "ob_gins.yaml"
    try:
        with open(yaml_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as e:
        print("Failed to read configuration file")

    # 时间窗口与迭代次数
    windows = int(config["windows"])
    num_iterations = int(config["num_iterations"])
    # starttime = int(config["starttime"])
    # endtime = int(config["endtime"])

    print(f"windows = {windows}")
    print(f"num_iterations = {num_iterations}")
    max_opt_nodes = int(os.environ.get("OB_GINS_MAX_OPT_NODES", "0"))
    if max_opt_nodes > 0:
        print(f"max_opt_nodes = {max_opt_nodes}")
    verbose_optimizer = os.environ.get("OB_GINS_VERBOSE", "0") == "1"
    print_opt_summary = os.environ.get("OB_GINS_PRINT_OPT", "1") == "1"
    
    device = 'cpu'  # 'cuda' or 'cpu
    # 与官方 BA 示例一致：优先用 float64 提升数值稳定性（尤其是大权重先验、信息矩阵加权等场景）
    dtype = torch.float64  # torch.float64 or torch.float32'

    # 初始化信息
    initvel = np.array(config["initvel"], dtype=np.float64).reshape(3)
    initatt = np.array(config["initatt"], dtype=np.float64).reshape(3) * D2R
    initbg = np.array(config["initgb"], dtype=np.float64).reshape(3) * D2R / 3600.0
    initba = np.array(config["initab"], dtype=np.float64).reshape(3) * 1e-5

    # print(f"initvel = {initvel}")
    # print(f"initatt = {initatt}")
    # print(f"initbg  = {initbg}")
    # print(f"initba  = {initba}")

    # 数据路径
    gnss_path = repo_root / str(config["gnssfile"])
    imu_path = repo_root / str(config["imufile"])
    output_path = repo_root / str(config["outputpath"])
    imu_data_len = int(config["imudatalen"])
    imu_data_rate = int(config["imudatarate"])
    os.makedirs(output_path, exist_ok=True)
    nav_result_path = output_path / "python_nav_result.txt"
    with open(nav_result_path, "w") as f:
        pass

    # print(f"gnss_path = {gnss_path}")
    # print(f"imu_path  = {imu_path}")
    # print(f"output_path = {output_path}")
    # print(f"imu_data_len = {imu_data_len}")
    # print(f"imu_data_rate = {imu_data_rate}")

    gnssfile = GnssFileLoader(np.loadtxt(gnss_path))
    imufile = ImuFileLoader(np.loadtxt(imu_path), imu_data_rate)

    gnss_flag, starttime, endtime = readGNSSStartEndTime(gnss_path)
    if not gnss_flag:
        raise FileNotFoundError(f"GNSS file {gnss_path} not found or invalid format.")

    # print(f"gnss_flag = {gnss_flag}")
    # print(f"starttime = {starttime}")
    # print(f"endtime   = {endtime}")

    antlever = np.array(config["antlever"], dtype=np.float64).reshape(3)
    odolever = np.array(config["odolever"], dtype=np.float64).reshape(3)
    bodyangle = np.array(config["bodyangle"], dtype=np.float64).reshape(3) * D2R

    # print(f"antlever = {antlever}")
    # print(f"odolever = {odolever}")
    # print(f"bodyangle = {bodyangle}")

    parameters = IntegrationParameters()
    parameters.gyr_arw      = float(config["imumodel"]["arw"])   * D2R / 60.0
    parameters.gyr_bias_std = float(config["imumodel"]["gbstd"]) * D2R / 3600.0
    parameters.acc_vrw      = float(config["imumodel"]["vrw"])   / 60.0
    parameters.acc_bias_std = float(config["imumodel"]["abstd"]) * 1e-5
    parameters.corr_time    = float(config["imumodel"]["corrtime"]) * 3600.0

    # print(f"gyr_arw      = {parameters.gyr_arw}")
    # print(f"gyr_bias_std = {parameters.gyr_bias_std}")
    # print(f"acc_vrw      = {parameters.acc_vrw}")
    # print(f"acc_bias_std = {parameters.acc_bias_std}")
    # print(f"corr_time    = {parameters.corr_time}")

    imu_pre = None
    imu_cur = imufile.next()
    while imu_cur.time < starttime:
        imu_pre = imu_cur
        imu_cur = imufile.next()
    gnss = gnssfile.next()
    while gnss.time < starttime:
        gnss = gnssfile.next()

    station_origin = gnss.xyz
    parameters.gravity = config["gravity"]
    parameters.station = station_origin

    # print(f"station_origin = {station_origin}")
    # print(f"gravity = {parameters.gravity}")

    # 初始化列表（相当于 std::vector）
    # statelist = [IntegrationState() for _ in range(windows + 1)]
    # stateDatalist = [IntegrationStateData() for _ in range(windows + 1)]
    statelist = [None] * (windows + 1)
    stateDatalist = [None] * (windows + 1)

    preintegrationlist = []
    gnsslist = []
    timelist = []

    # 计算初始四元数：欧拉角 → 四元数（[x, y, z, w]）
    quat = Rotation.from_euler('xyz', initatt).as_quat()

    # 计算初始位置：GNSS位置 - R * 杆臂
    rotmat = Rotation.from_quat(quat).as_matrix()
    init_p = gnss.xyz - rotmat @ antlever

    # ====== 平移、速度、bias 都是 torch.Tensor ======
    p_tensor = torch.tensor(init_p, dtype=dtype, device=device).unsqueeze(0)  # (1,3)
    v_tensor = torch.tensor(initvel, dtype=dtype, device=device).unsqueeze(0)  # (1,3)
    bg_tensor = torch.tensor(initbg, dtype=dtype, device=device).unsqueeze(0)  # (1,3)
    ba_tensor = torch.tensor(initba, dtype=dtype, device=device).unsqueeze(0)  # (1,3)
    # ====== 姿态：四元数 -> 旋转矩阵 ======
    # 注意 SciPy 默认四元数顺序: (x, y, z, w)，和你传入的 quat 保持一致
    rotmat = Rotation.from_quat(quat).as_matrix()  # (3,3)
    rotmat_tensor = torch.tensor(rotmat, dtype=dtype, device=device).unsqueeze(0)  # (1,3,3)
    # ====== 拼接成 SE3: [R | t] ======
    pose_mat = torch.cat([rotmat_tensor, p_tensor.unsqueeze(-1)], dim=-1)  # (1,3,4)
    # ====== mix: v + bg + ba ======
    mix_tensor = torch.cat([v_tensor, bg_tensor, ba_tensor], dim=1)  # (1,9)

    # 创建 IntegrationState 对象
    state_curr = IntegrationState(name_prefix="state0" , dtype=dtype)
    state_curr.time = round(gnss.time)
    # ====== 更新 IntegrationState 的其他成员 ======
    state_curr.p.update(p_tensor)
    state_curr.v.update(v_tensor)
    state_curr.bg.update(bg_tensor)
    state_curr.ba.update(ba_tensor)
    state_curr.q.update(rotmat_tensor)  # SO3 变量
    # state_curr.pose.update(pose_mat)    # SE3 变量
    # state_curr.mix.update(mix_tensor)   # mix 变量

    # print(f"state_curr.time = {state_curr.time}")
    # print(f"state_curr.p = {state_curr.p.tensor}")
    # print(f"state_curr.q quat xyzw = {quat}")
    # print(f"state_curr.q matrix = {state_curr.q.tensor}")
    # print(f"rotation matrix = \n{rotmat}")
    # print(f"state_curr.v = {state_curr.v.tensor}")
    # print(f"state_curr.bg = {state_curr.bg.tensor}")
    # print(f"state_curr.ba = {state_curr.ba.tensor}")

    # print(f"state_curr.pose = {state_curr.pose.tensor}")
    # print(f"state_curr.mix = {state_curr.mix.tensor}")

    # 将当前状态保存到第一个位置
    statelist[0] = state_curr
    stateDatalist[0] = IntegrationStateData(-1, state_curr, dtype=dtype)
    gnsslist.append(gnss)

    sow = round(gnss.time)
    timelist.append(sow)

    # print(f"sow = {sow}")

    # 初始预积分
    preintegration = PreintegrationNormal(parameters, imu_pre, state_curr, dtype=dtype, device=device)
    preintegrationlist.append(preintegration)

    # 读取下一个整秒 GNSS
    gnss = gnssfile.next()

    # 下一个积分节点
    sow += INTEGRATION_LENGTH

    # print(f"sow = {sow}")

    opt_count = 0
    last_err = None
    stopped_early_reason = None
    progress = ProgressPrinter(starttime, endtime, max_opt_nodes)
    progress.update(starttime, opt_count, 1, len(gnsslist), force=True)

    for i in range(0, 10**9):  # 相当于无限循环
        if imu_cur.time > endtime:
            break

        preintegrationlist[-1].addNewImu(imu_cur)
        # print(f"preintegrationlist[-1].imu_buffer.size = {preintegrationlist[-1].imu_buffer.__len__()}")
        # print(f"imu_cur.time = {imu_cur.time}, imu_cur.dt = {imu_cur.dt}, imu_cur.gyr = {imu_cur.gyr}, imu_cur.acc = {imu_cur.acc}")

        imu_pre = imu_cur
        imu_cur = imufile.next()

        state_curr = preintegrationlist[-1].currentState()
        # print(f"{i}=================================")
        # print(f"state_curr.time = {state_curr.time}")
        # print(f"state_curr.p = {state_curr.p.tensor}")
        # print(f"state_curr.v = {state_curr.v.tensor}")
        # print(f"state_curr.q matrix = {state_curr.q.tensor}")

        if imu_cur.time > sow:
            # print(f"gnss.time: {gnss.time}")
            # print(f"sow = {sow}")
            if abs(gnss.time - sow) < MINIMUM_INTERVAL:
                # print(f"insert gnss at time {gnss.time}, pos {gnss.xyz}")
                gnsslist.append(gnss)
                # print(gnss.time)
                gnss = gnssfile.next()
                # print(gnss.time)

                # print(f"----------flash gnss------------")
                # print(f"gnss.time: {gnss.time}")
                # print(f"gnsslist.size = {gnsslist.__len__()}")
                # print(f"gnss.time = {gnss.time}, gnss.xyz = {gnss.xyz}")

            isneed = isNeedInterpolation(imu_pre, imu_cur, sow)

            # print(f"imu_pre.time = {imu_pre.time}, imu_pre.dt = {imu_pre.dt}, imu_pre.gyr = {imu_pre.gyr}, imu_pre.acc = {imu_pre.acc}")
            # print(f"imu_cur.time = {imu_cur.time}, imu_cur.dt = {imu_cur.dt}, imu_cur.gyr = {imu_cur.gyr}, imu_cur.acc = {imu_cur.acc}")
            # print(f"sow = {sow}, isneed = {isneed}")

            if isneed == -1:
                pass  # 什么都不做
            elif isneed == 1:
                # 直接加入 imu_cur
                preintegrationlist[-1].addNewImu(imu_cur)
                imu_pre = imu_cur
                imu_cur = imufile.next()
            elif isneed == 2:
                imuInterpolation(imu_cur, imu_pre, imu_cur, sow)
                preintegrationlist[-1].addNewImu(imu_pre)

            # 下一个积分节点
            timelist.append(sow)
            sow += INTEGRATION_LENGTH

            # 当前整秒状态加入到滑窗中
            state_curr = preintegrationlist[-1].currentState()
            statelist[preintegrationlist.__len__()] = copy.deepcopy(state_curr)
            stateDatalist[preintegrationlist.__len__()] = IntegrationStateData(i, copy.deepcopy(state_curr), dtype=dtype)

            # print(f"preintegrationlist.size = {preintegrationlist.__len__()}")
            # print(f"state_curr.time = {state_curr.time}")
            # print(f"state_curr.p = {state_curr.p.tensor}")
            # print(f"state_curr.q matrix = {state_curr.q.tensor}")
            # print(f"state_curr.v = {state_curr.v.tensor}")
            # print(f"state_curr.bg = {state_curr.bg.tensor}")
            # print(f"state_curr.ba = {state_curr.ba.tensor}")

            # 构建优化问题, 选择优化器,
            # objective = th.Objective()
            objective = th.Objective(dtype=dtype)

            # 存储优化变量
            p_vars = []
            q_vars = []
            mix_vars = []
            for k in range(len(preintegrationlist) + 1):
                p_vars.append(stateDatalist[k].p)       # position, global additive
                q_vars.append(stateDatalist[k].q)       # attitude, right perturbation
                mix_vars.append(stateDatalist[k].mix)   # [v(3) bg(3) ba(3)]

                # print(f"p_vars[{k}].tensor = {p_vars[k].tensor}")
                # print(f"q_vars[{k}].tensor = {q_vars[k].tensor}")
                # print(f"mix_vars[{k}].tensor = {mix_vars[k].tensor}")

            # print(f"preintegrationlist.size = {preintegrationlist.__len__()}")

            # -------- 添加因子 --------
            # GNSS因子
            for idx, gnss_ in enumerate(gnsslist):
                # print(f"idx = {idx}, gnss.time = {gnss.time}, gnss.xyz = {gnss.xyz}")
                for k in range(len(preintegrationlist) + 1):
                    if abs(gnss_.time - timelist[k]) < MINIMUM_INTERVAL:
                        gnss_factor = GnssFactor(
                            f"gnss_factor_{idx}",
                            p_vars[k],
                            q_vars[k],
                            gnss_,
                            antlever,
                            dtype=dtype,
                            device=device,
                        )
                        objective.add(huberize(gnss_factor, radius=1.0))
                        break

            # print(f"gnsslist.size = {gnsslist.__len__()}")
            # print(f"preintegrationlist.size = {preintegrationlist.__len__()}")

            # -------- 添加先验因子来锚定窗口第一个状态 --------
            add_initial_state_prior(objective, stateDatalist[0], dtype, device, str(opt_count))

            # # 创建一个权重非常大的对角矩阵作为先验

            # prior_weight_pose = th.ScaleCostWeight(
            #     torch.tensor(1e6, dtype=dtype, device=device)
            # )

            # # 创建一个目标姿态，其值与初始姿态相同，但不参与优化

            # target_pose_0 = th.SE3(tensor=pose_vars[0].tensor.clone(), name="target_pose_0")
            # # 添加姿态先验因子

            # pose_prior_factor = th.Difference(
            #     pose_vars[0],
            #     target_pose_0,
            #     cost_weight=prior_weight_pose,
            #     name="pose_prior_factor"
            # )
            # objective.add(pose_prior_factor)

            # # 为mix变量（速度和偏置）也添加先验
            # prior_weight_mix = th.ScaleCostWeight(
            #     torch.tensor(1e6, dtype=dtype, device=device)
            # )
            # target_mix_0 = th.Vector(tensor=mix_vars[0].tensor.clone(), name="target_mix_0")

            # mix_prior_factor = th.Difference(
            #     mix_vars[0],
            #     target_mix_0,
            #     cost_weight=prior_weight_mix,
            #     name="mix_prior_factor"
            # )

            # objective.add(mix_prior_factor)

            # 预积分因子
            for idx in range(len(preintegrationlist)):
                preint_factor = PreintegrationFactor(
                    f"preint_factor_{idx}",
                    p_vars[idx],
                    q_vars[idx],
                    mix_vars[idx],
                    p_vars[idx + 1],
                    q_vars[idx + 1],
                    mix_vars[idx + 1],
                    preintegrationlist[idx]
                )
                # print(f"p_vars[{idx}].tensor = {p_vars[idx].tensor}")
                # print(f"q_vars[{idx}].tensor = {q_vars[idx].tensor}")
                # print(f"mix_vars[{idx}].tensor = {mix_vars[idx].tensor}")
                # print(f"p_vars[{idx+1}].tensor = {p_vars[idx+1].tensor}")
                # print(f"q_vars[{idx+1}].tensor = {q_vars[idx+1].tensor}")
                # print(f"mix_vars[{idx+1}].tensor = {mix_vars[idx+1].tensor}")
                objective.add(preint_factor)

            # -------- 构建优化问题 --------
            # 不需要 OptimizationProblem，直接用 objective
            optimizer = th.LevenbergMarquardt(
                objective,
                max_iterations=num_iterations,
                step_size=1.0,
                verbose=verbose_optimizer,
            )

            # 包一层 TheseusLayer
            layer = th.TheseusLayer(optimizer)

            # -------- 运行优化 --------
            # 把初始值放入 inputs
            inputs = {}
            for p in p_vars:
                inputs[p.name] = p.tensor.clone()
            for q in q_vars:
                inputs[q.name] = q.tensor.clone()
            for mix in mix_vars:
                inputs[mix.name] = mix.tensor.clone()

            optimized_vars, info = layer.forward(
                inputs,
                optimizer_kwargs={"verbose": verbose_optimizer}
            )

            # 将优化后的结果回写到滑窗状态中，供后续滑窗/预积分继续使用
            for k in range(len(p_vars)):
                stateDatalist[k].update_from_optimized_tensors(optimized_vars)
                statelist[k] = stateDatalist[k].to_state(name_prefix=f"state{k}")

            # 打印本次优化后的位置信息（默认打印窗口末端，也就是最新状态）
            opt_count += 1
            last_p = optimized_vars[p_vars[-1].name][0].detach().cpu().numpy()
            last_err = float(info.last_err.detach().cpu().reshape(-1)[0]) if hasattr(info, "last_err") else float("nan")
            # if print_opt_summary:
            #     print(
            #         f"[OPT {opt_count}] time={int(round(timelist[-1]))} "
            #         f"nodes={len(p_vars)} gnss={len(gnsslist)} imu={len(preintegrationlist)} "
            #         f"err={last_err:.6e} p_last="
            #         f"[{last_p[0]:.6f}, {last_p[1]:.6f}, {last_p[2]:.6f}]"
            #     )

            # -------- 输出处理进度 --------
            progress.update(
                timelist[-1],
                opt_count,
                len(preintegrationlist) + 1,
                len(gnsslist),
                last_err,
            )

            # ---------- 滑窗处理 ----------
            # if print_opt_summary:
            #     print(f"preintegrationlist.size = {preintegrationlist.__len__()}")
            #     print(f"windows = {windows}")
            if len(preintegrationlist) == windows:
                # 如果最早的timelist对齐最早的gnss，弹出gnss
                # print(f"i = {i} ------------------ Sliding Window ------------------")
                # print(f"gnsslist.size = {gnsslist.__len__()}")
                # GNSS 观测可能稀疏/缺失，滑窗时需要保护空列表
                if gnsslist and round(timelist[0]) == round(gnsslist[0].time):
                    gnsslist.pop(0)
                    pass
                    # # 先丢掉早于窗口起点的 GNSS
                    # while gnsslist and (gnsslist[0].time < timelist[0] - MINIMUM_INTERVAL):
                    #     gnsslist.pop(0)
                    # # 若窗口起点刚好有 GNSS，则弹出对应观测
                    # if gnsslist and abs(gnsslist[0].time - timelist[0]) < MINIMUM_INTERVAL:
                    #     print(f"current time {gnsslist[0].time}, current pos {gnsslist[0].xyz}")
                    #     gnsslist.pop(0)
                timelist.pop(0)
                preintegrationlist.pop(0)
                # 状态左移
                for k in range(windows):
                    statelist[k] = statelist[k + 1]
                    stateDatalist[k] = stateDatalist[k + 1]
                # 更新当前状态为最后一个
                state_curr = statelist[windows]
            else:
                state_curr = statelist[len(preintegrationlist)]

            writeNavResult(timelist[-1], state_curr, nav_result_path)

            preintegrationlist.append(
                PreintegrationNormal(parameters, imu_pre, state_curr, dtype=dtype, device=device)
            )

            if max_opt_nodes > 0 and opt_count >= max_opt_nodes:
                stopped_early_reason = f"reached OB_GINS_MAX_OPT_NODES={max_opt_nodes}"
                break
        else:
            integration = preintegrationlist[-1]  # 相当于 rbegin()
            writeNavResult(integration.endTime(), integration.currentState(), nav_result_path)

    final_time = timelist[-1] if timelist else starttime
    progress.finish(
        final_time,
        opt_count,
        len(preintegrationlist) + 1,
        len(gnsslist),
        last_err,
        stopped_early_reason or "done",
    )
