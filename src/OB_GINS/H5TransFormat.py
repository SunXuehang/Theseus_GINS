import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
import argparse
from pathlib import Path
from scipy.spatial.transform import Rotation


def find_repo_root() -> Path:
    path = Path(__file__).resolve()
    for parent in [path.parent, *path.parents]:
        if (parent / "dataset").exists():
            return parent
    raise FileNotFoundError("Failed to locate top-level dataset directory")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert an H5 trajectory dataset to the shared OB_GINS text format.")
    parser.add_argument(
        "h5file",
        nargs="?",
        default=os.environ.get("PEDLOC_H5_FILE"),
        help="Input H5 file path. Can also be provided by PEDLOC_H5_FILE.",
    )
    parser.add_argument(
        "--key",
        default=os.environ.get("PEDLOC_H5_KEY", "hjj_F2_server_10_5"),
        help="Dataset key under the H5 'test' group.",
    )
    args = parser.parse_args()
    if not args.h5file:
        raise ValueError("Please provide an H5 file path or set PEDLOC_H5_FILE.")

    repo_root = find_repo_root()
    h5file_data_path = args.h5file
    GNSS_output_path = repo_root / "dataset/GNSS_RTK.pos"
    IMU_output_path = repo_root / "dataset/ADIS16465.txt"
    
    h5_data = h5py.File(h5file_data_path)
    data_node = h5_data['test']
    
    # for key in data_node.keys():
    #     print(f"Key: {key}")

    key = args.key
    
    v_node = data_node[key]
    gt_ts = v_node['ts'][()]
    qua_data = v_node['qua'][()]
    gt_pos = v_node['pos'][()]
    acc_data = v_node['acc'][()]
    gyr_data = v_node['gyr'][()]
    
    q_xyzw = qua_data[:, [1, 2, 3, 0]]  # 四元数 (x, y, z, w)
    R = Rotation.from_quat(q_xyzw).as_matrix()  # 转换为旋转矩阵 (N, 3, 3)
    acc_n = np.einsum('ijk,ik->ij', R, acc_data)  # 转换为NED坐标系 (N, 3)
    
    # plt.figure()
    # plt.plot(gt_ts, acc_n[:, 0], label='acc_x')
    # plt.plot(gt_ts, acc_n[:, 1], label='acc_y')
    # plt.plot(gt_ts, acc_n[:, 2], label='acc_z')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Acceleration (m/s^2)')
    # plt.legend()
    # plt.grid()
    # plt.show()
    
    # R_enu2ned = np.array([[0, 1,  0],
    #                     [1, 0,  0],
    #                     [0, 0, -1]])
            
    gt_ts = gt_ts.reshape(-1, 1)                # shape: (N, 1)
    # std_dev = np.ones_like(gt_pos) * 0.01          # shape: (N, 3)
    # gt_pos = (R_enu2ned @ gt_pos.T).T  # 转换为NED坐标系
    GNSS_output = np.hstack([gt_ts, gt_pos])
    GNSS_output = GNSS_output[::5, :]
    os.makedirs(os.path.dirname(GNSS_output_path), exist_ok=True)
    np.savetxt(GNSS_output_path, GNSS_output, fmt="%.8f", delimiter='\t')
    
    # gyr_data = (R_enu2ned @ gyr_data.T).T  # 转换为NED坐标系
    # acc_data = (R_enu2ned @ acc_data.T).T
    IMU_output = np.hstack([gt_ts, gyr_data, acc_data])
    os.makedirs(os.path.dirname(IMU_output_path), exist_ok=True)
    np.savetxt(IMU_output_path, IMU_output, fmt="%.8f", delimiter='\t')
    
    # plt.figure()
    # plt.plot(gt_pos[:, 0], gt_pos[:, 1], marker='o', label='local')
    # plt.scatter(gt_pos[0, 0], gt_pos[0, 1], label='Start', s=100)
    # plt.scatter(gt_pos[-1, 0], gt_pos[-1, 1], label='End', s=100)   
    # plt.legend()
    # plt.axis('equal')
    # plt.grid()
    # plt.show()
    
    # pass



# Key: dzw_F1_server_13_2
# Key: dzw_F1_server_16_0
# Key: dzw_F1_server_16_3
# Key: dzw_F1_server_16_4
# Key: dzw_F1_server_19_6
# Key: dzw_F1_server_1_2
# Key: dzw_F1_server_21_2
# Key: dzw_F1_server_24_1
# Key: dzw_F1_server_2_2
# Key: dzw_F1_server_4_3
# Key: dzw_F1_server_5_0
# Key: dzw_F1_server_5_1
# Key: dzw_F1_server_6_0
# Key: dzw_F1_server_7_1
# Key: fkn_F1_server_11_1
# Key: fkn_F1_server_12_5
# Key: fkn_F1_server_13_2
# Key: fkn_F1_server_14_8
# Key: fkn_F1_server_15_4
# Key: fkn_F1_server_15_6
# Key: fkn_F1_server_3_0
# Key: fkn_F1_server_3_6
# Key: fkn_F1_server_4_3
# Key: fkn_F1_server_5_1
# Key: fkn_F1_server_5_3
# Key: fkn_F1_server_6_1
# Key: fkn_F1_server_8_1
# Key: fkn_F1_server_9_3
# Key: gzt_F2_server_0_0
# Key: gzt_F2_server_10_0
# Key: gzt_F2_server_25_0
# Key: gzt_F2_server_26_1
# Key: gzt_F2_server_32_0
# Key: gzt_F2_server_3_0
# Key: gzt_F2_server_4_2
# Key: gzt_F2_server_9_0
# Key: hdf_F2_server_17_1
# Key: hdf_F2_server_24_1
# Key: hdf_F2_server_2_0
# Key: hjj_F2_server_10_1
# Key: hjj_F2_server_10_5
# Key: hjj_F2_server_12_0
# Key: hjj_F2_server_15_3
# Key: hjj_F2_server_17_6
# Key: hjj_F2_server_28_3
# Key: jz_B3_server_15_1
# Key: jz_B3_server_16_2
# Key: jz_B3_server_19_4
# Key: jz_B3_server_1_0
# Key: jz_B3_server_3_0
# Key: jz_B3_server_3_5
# Key: jz_B3_server_5_4
# Key: jz_B3_server_9_1
# Key: lcl_B1_server_13_1
# Key: lcl_B1_server_13_6
# Key: lcl_B1_server_14_1
# Key: lcl_B1_server_14_5
# Key: lcl_B1_server_1_0
# Key: lcl_B1_server_2_3
# Key: lcl_B1_server_2_4
# Key: lcl_B1_server_3_6
# Key: lcl_B1_server_7_0
# Key: lcl_B1_server_8_6
# Key: lry_F2_server_1_0
# Key: lry_F2_server_1_2
# Key: lry_F2_server_7_0
# Key: lry_F2_server_7_1
# Key: lry_F2_server_7_2
# Key: lry_F2_server_9_0
# Key: lry_F2_server_9_3
# Key: lxr_F2_server_17_1
# Key: lxr_F2_server_17_4
# Key: lxr_F2_server_17_5
# Key: lxr_F2_server_3_1
# Key: lxr_F2_server_6_2
# Key: mbj_B3_server_0_1
# Key: mbj_B3_server_14_0
# Key: mbj_B3_server_15_0
# Key: mbj_B3_server_15_5
# Key: mbj_B3_server_18_4
# Key: mbj_B3_server_1_2
# Key: mbj_B3_server_23_4
# Key: mbj_B3_server_30_5
# Key: mbj_B3_server_30_6
# Key: mbj_B3_server_31_1
# Key: mbj_B3_server_32_2
# Key: mlp_B1_server_0_0
# Key: mlp_B1_server_10_3
# Key: mlp_B1_server_11_2
# Key: mlp_B1_server_11_5
# Key: mlp_B1_server_12_1
# Key: mlp_B1_server_12_2
# Key: mlp_B1_server_14_2
# Key: mlp_B1_server_17_2
# Key: mlp_B1_server_17_4
# Key: mlp_B1_server_18_0
# Key: mlp_B1_server_4_0
# Key: mlp_B1_server_8_1
# Key: mlp_B1_server_9_1
# Key: pyq_B1_server_12_0
# Key: pyq_B1_server_14_2
# Key: pyq_B1_server_15_3
# Key: pyq_B1_server_16_0
# Key: pyq_B1_server_20_6
# Key: pyq_B1_server_23_0
# Key: pyq_B1_server_23_6
# Key: qtq_F1_server_0_4
# Key: qtq_F1_server_0_6
# Key: qtq_F1_server_11_0
# Key: qtq_F1_server_14_1
# Key: qtq_F1_server_14_4
# Key: qtq_F1_server_17_1
# Key: qtq_F1_server_4_4
# Key: qtq_F1_server_5_1
# Key: qtq_F1_server_8_1
# Key: qtq_F1_server_9_4
# Key: qyq_F1_server_11_0
# Key: qyq_F1_server_11_2
# Key: qyq_F1_server_11_3
# Key: qyq_F1_server_4_2
# Key: qyq_F1_server_4_4
# Key: qyq_F1_server_4_6
# Key: qyq_F1_server_7_3
# Key: qyq_F1_server_9_1
# Key: sxq_F3_server_10_4
# Key: sxq_F3_server_4_0
# Key: sxq_F3_server_6_3
# Key: sxq_F3_server_7_0
# Key: sxq_F3_server_7_4
# Key: sxq_F3_server_8_0
# Key: syz_B3_server_12_6
# Key: syz_B3_server_14_1
# Key: syz_B3_server_15_3
# Key: syz_B3_server_16_1
# Key: syz_B3_server_1_4
# Key: syz_B3_server_2_0
# Key: syz_B3_server_7_1
# Key: syz_B3_server_7_4
# Key: szt_B3_server_14_1
# Key: szt_B3_server_15_1
# Key: szt_B3_server_17_2
# Key: szt_B3_server_4_2
# Key: szt_B3_server_4_3
# Key: szt_B3_server_8_4
# Key: wj_F3_server_0_1
# Key: wj_F3_server_10_0
# Key: wj_F3_server_11_1
# Key: wj_F3_server_25_0
# Key: wj_F3_server_29_3
# Key: wj_F3_server_29_6
# Key: wj_F3_server_30_3
# Key: wj_F3_server_33_3
# Key: wj_F3_server_3_1
# Key: wj_F3_server_5_3
# Key: wj_F3_server_5_4
# Key: wj_F3_server_8_2
# Key: wx_B3_server_11_4
# Key: wx_B3_server_11_5
# Key: wx_B3_server_13_0
# Key: wx_B3_server_15_2
# Key: wx_B3_server_19_2
# Key: wx_B3_server_1_3
# Key: wx_B3_server_3_4
# Key: wx_B3_server_8_3
# Key: wx_B3_server_9_3
# Key: xzz_B1_server_0_4
# Key: xzz_B1_server_16_5
# Key: xzz_B1_server_19_2
# Key: xzz_B1_server_19_7
# Key: xzz_B1_server_1_1
# Key: xzz_B1_server_2_0
# Key: xzz_B1_server_4_3
# Key: xzz_B1_server_7_5
# Key: xzz_B1_server_8_1
# Key: xzz_B1_server_8_3
# Key: ysq_F3_server_0_1
# Key: ysq_F3_server_10_3
# Key: ysq_F3_server_12_5
# Key: ysq_F3_server_1_3
# Key: ysq_F3_server_1_4
# Key: ysq_F3_server_4_1
# Key: yyh_F3_server_0_1
# Key: yyh_F3_server_0_2
# Key: yyh_F3_server_11_1
# Key: yyh_F3_server_12_0
# Key: yyh_F3_server_12_5
# Key: yyh_F3_server_18_3
# Key: yyh_F3_server_19_2
# Key: yyh_F3_server_2_0
# Key: yyh_F3_server_2_5
# Key: yyh_F3_server_6_3
# Key: yyh_F3_server_9_4
# Key: zbb_F2_server_10_1
# Key: zbb_F2_server_10_3
# Key: zbb_F2_server_16_3
# Key: zbb_F2_server_18_1
# Key: zbb_F2_server_21_6
# Key: zbb_F2_server_24_2
# Key: zbb_F2_server_27_1
# Key: zxc_F1_server_10_0
# Key: zxc_F1_server_14_6
# Key: zxc_F1_server_17_1
# Key: zxc_F1_server_1_0
# Key: zxc_F1_server_1_4
# Key: zxc_F1_server_2_4
# Key: zxc_F1_server_7_1
# Key: zxr_F3_server_0_4
# Key: zzr_B1_server_10_0
# Key: zzr_B1_server_10_2
# Key: zzr_B1_server_1_0
# Key: zzr_B1_server_2_6
# Key: zzr_B1_server_4_4
# Key: zzr_B1_server_7_0
            
            
            
            
        
        
        
        
        
        
    
    
    
