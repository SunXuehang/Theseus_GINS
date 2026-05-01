/*
 * OB_GINS: An Optimization-Based GNSS/INS Integrated Navigation System
 *
 * Copyright (C) 2022 i2Nav Group, Wuhan University
 *
 *     Author : Hailiang Tang
 *    Contact : thl@whu.edu.cn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "src/common/earth.h"
#include "src/common/types.h"

#include "src/fileio/filesaver.h"
#include "src/fileio/gnssfileloader.h"
#include "src/fileio/imufileloader.h"

#include "src/factors/gnss_factor.h"
#include "src/factors/marginalization_factor.h"
#include "src/factors/pose_manifold.h"
#include "src/preintegration/imu_error_factor.h"
#include "src/preintegration/preintegration.h"
#include "src/preintegration/preintegration_factor.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <deque>
#include <iomanip>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <stdexcept>
#include <cstdlib>

#define INTEGRATION_LENGTH 1.0
#define MINIMUM_INTERVAL 0.001

int isNeedInterpolation(const IMU &imu0, const IMU &imu1, double mid);
void imuInterpolation(const IMU &imu01, IMU &imu00, IMU &imu11, double mid);

void writeNavResult(double time, const Vector3d &origin, const IntegrationState &state, FileSaver &navfile,
                    FileSaver &errfile);

bool readGNSSStartEndTime(const std::string& gnsspath, int& start_time, int& end_time);

std::filesystem::path findRepoRoot() {
    auto path = std::filesystem::current_path();
    while (true) {
        if (std::filesystem::exists(path / "dataset" / "ob_gins.yaml")) {
            return path;
        }
        if (!path.has_parent_path() || path == path.parent_path()) {
            throw std::runtime_error("Failed to locate dataset/ob_gins.yaml from current path");
        }
        path = path.parent_path();
    }
}

int main(int argc, char *argv[]) {

    // if (argc != 2) {
    //     std::cout << "usage: ob_gins ob_gins.yaml" << std::endl;
    //     return -1;
    // }

    std::cout << "\nOB_GINS: An Optimization-Based GNSS/INS Integrated Navigation System\n\n";

    try {
        std::filesystem::current_path(findRepoRoot());
    } catch (const std::exception &exception) {
        std::cout << exception.what() << std::endl;
        return -1;
    }

    std::cout << "Current working directory: "
              << std::filesystem::current_path().string() << std::endl;

    auto ts = absl::Now();

    std::cout << "1: " << std::endl;

    // 读取配置
    // load configuration
    YAML::Node config;
    std::vector<double> vec;
    try {
        // config = YAML::LoadFile(argv[1]);
        config = YAML::LoadFile("dataset/ob_gins.yaml");
        // std::cout << argv[1] << std::endl;
    } catch (YAML::Exception &exception) {
        std::cout << "Failed to read configuration file" << std::endl;
        return -1;
    }

    std::cout << "dataset/ob_gins.yaml" << std::endl;

    if (const char *debug_file = std::getenv("OB_GINS_DEBUG_FILE")) {
        if (std::string(debug_file).size() > 0) {
            std::ofstream clear_fout(debug_file, std::ios::out);
            if (!clear_fout.is_open()) {
                std::cerr << "无法清空文件！" << std::endl;
                return -1;
            }
            clear_fout.close();
        }
    }

    // 时间信息     
    // processing time
    int windows   = config["windows"].as<int>();
    // int starttime = config["starttime"].as<int>();
    // int endtime   = config["endtime"].as<int>();

    // 迭代次数
    // number of iterations
    int num_iterations = config["num_iterations"].as<int>();

    std::cout << "windows: " << windows << std::endl;
    std::cout << "num_iterations: " << num_iterations << std::endl;

    // 初始化信息
    // initialization
    vec = config["initvel"].as<std::vector<double>>();
    Vector3d initvel(vec.data());
    vec = config["initatt"].as<std::vector<double>>();
    Vector3d initatt(vec.data());
    initatt *= D2R;

    vec = config["initgb"].as<std::vector<double>>();
    Vector3d initbg(vec.data());
    initbg *= D2R / 3600.0;
    vec = config["initab"].as<std::vector<double>>();
    Vector3d initba(vec.data());
    initba *= 1.0e-5;

    std::cout << "initvel: " << initvel.transpose() << std::endl;
    std::cout << "initatt: " << initatt.transpose() << std::endl;
    std::cout << "initbg: " << initbg.transpose() << std::endl;
    std::cout << "initba: " << initba.transpose() << std::endl;

    // 数据文件
    // data file
    std::string gnsspath   = config["gnssfile"].as<std::string>();
    std::string imupath    = config["imufile"].as<std::string>();
    std::string outputpath = config["outputpath"].as<std::string>();
    int imudatalen         = config["imudatalen"].as<int>();
    int imudatarate        = config["imudatarate"].as<int>();

    std::cout << "gnssfile: " << gnsspath << std::endl;
    std::cout << "imufile: " << imupath << std::endl;
    std::cout << "outputpath: " << outputpath << std::endl;
    std::cout << "imudatalen: " << imudatalen << std::endl;
    std::cout << "imudatarate: " << imudatarate << std::endl;

    GnssFileLoader gnssfile(gnsspath);
    ImuFileLoader imufile(imupath, imudatalen, imudatarate);
    FileSaver navfile(outputpath + "/cpp_nav_result.txt", 11, FileSaver::TEXT);
    FileSaver errfile(outputpath + "/cpp_imu_error.bin", 7, FileSaver::BINARY);
    if (!imufile.isOpen() || !navfile.isOpen() || !navfile.isOpen() || !errfile.isOpen()) {
        std::cout << "Failed to open data file" << std::endl;
        return -1;
    }

    int starttime = 0;
    int endtime = 0;
    readGNSSStartEndTime(gnsspath, starttime, endtime);

    std::cout << "starttime: " << starttime << std::endl;
    std::cout << "endtime: " << endtime << std::endl;

    // 安装参数
    // installation parameters
    vec = config["antlever"].as<std::vector<double>>();
    Vector3d antlever(vec.data());
    vec = config["odolever"].as<std::vector<double>>();
    Vector3d odolever(vec.data());
    vec = config["bodyangle"].as<std::vector<double>>();
    Vector3d bodyangle(vec.data());
    bodyangle *= D2R;

    std::cout << "antlever: " << antlever.transpose() << std::endl;
    std::cout << "odolever: " << odolever.transpose() << std::endl;
    std::cout << "bodyangle: " << bodyangle.transpose() << std::endl;

    // IMU噪声参数
    // IMU noise parameters
    auto parameters          = std::make_shared<IntegrationParameters>();
    parameters->gyr_arw      = config["imumodel"]["arw"].as<double>() * D2R / 60.0;
    parameters->gyr_bias_std = config["imumodel"]["gbstd"].as<double>() * D2R / 3600.0;
    parameters->acc_vrw      = config["imumodel"]["vrw"].as<double>() / 60.0;
    parameters->acc_bias_std = config["imumodel"]["abstd"].as<double>() * 1.0e-5;
    parameters->corr_time    = config["imumodel"]["corrtime"].as<double>() * 3600;

    std::cout << "gyr_arw: " << parameters->gyr_arw << std::endl;
    std::cout << "gyr_bias_std: " << parameters->gyr_bias_std << std::endl;
    std::cout << "acc_vrw: " << parameters->acc_vrw << std::endl;
    std::cout << "acc_bias_std: " << parameters->acc_bias_std << std::endl;
    std::cout << "corr_time: " << parameters->corr_time << std::endl;

    // 数据文件调整
    // data alignment
    IMU imu_cur, imu_pre;
    do {
        imu_pre = imu_cur;
        imu_cur = imufile.next();
    } while (imu_cur.time < starttime);

    GNSS gnss;
    do {
        gnss = gnssfile.next();
    } while (gnss.time < starttime);

    // 初始位置
    Vector3d station_origin = gnss.xyz;
    parameters->gravity     = config["gravity"].as<double>();
    parameters->station = station_origin;

    std::cout << "station_origin: " << station_origin.transpose() << std::endl;
    std::cout << "gravity: " << parameters->gravity << std::endl;

    std::vector<IntegrationState> statelist(windows + 1);
    std::vector<IntegrationStateData> statedatalist(windows + 1);
    std::deque<std::shared_ptr<PreintegrationBase>> preintegrationlist;
    std::deque<GNSS> gnsslist;
    std::deque<double> timelist;

    Preintegration::PreintegrationOptions preintegration_options = Preintegration::getOptions(false, false);

    // 初始状态
    // initialization
    IntegrationState state_curr = {
        .time = round(gnss.time), // 时间戳，取 GNSS（卫星导航系统）的时间并进行四舍五入
        .p    = gnss.xyz - Rotation::euler2quaternion(initatt) * antlever, // 初始位置
        .q    = Rotation::euler2quaternion(initatt), // 初始姿态 (欧拉角转四元数)
        .v    = initvel, // 初始速度
        .bg   = initbg, // 初始陀螺仪零偏
        .ba   = initba, // 初始加速度计零偏
    };
    std::cout << "Initilization at " << gnss.time << " s " << std::endl;

    std::cout << "state_curr.time: " << state_curr.time << std::endl;
    std::cout << "state_curr.p: " << state_curr.p.transpose() << std::endl;
    std::cout << "state_curr.q xyzw: " << state_curr.q.coeffs().transpose() << std::endl;
    std::cout << "state_curr.q matrix: " << state_curr.q.toRotationMatrix() << std::endl;
    std::cout << "state_curr.v: " << state_curr.v.transpose() << std::endl;
    std::cout << "state_curr.bg: " << state_curr.bg.transpose() << std::endl;
    std::cout << "state_curr.ba: " << state_curr.ba.transpose() << std::endl;

    statelist[0]     = state_curr;
    statedatalist[0] = Preintegration::stateToData(state_curr, preintegration_options);
    gnsslist.push_back(gnss);

    double sow = round(gnss.time);
    timelist.push_back(sow);

    std::cout << "sow:" << sow << std::endl;

    // 初始预积分
    // Initial preintegration
    preintegrationlist.emplace_back(
        Preintegration::createPreintegration(parameters, imu_pre, state_curr, preintegration_options));

    // 读取下一个整秒GNSS
    gnss                = gnssfile.next();
    // parameters->gravity = Earth::gravity(gnss.xyz);
    // gnss.xyz            = Earth::global2local(station_origin, gnss.xyz);

    // // 边缘化信息
    // std::shared_ptr<MarginalizationInfo> last_marginalization_info;
    // std::vector<double *> last_marginalization_parameter_blocks;

    // 下一个积分节点
    sow += INTEGRATION_LENGTH;

    std::cout << "sow:" << sow << std::endl;

    for(int miter = 0; miter < 1e99; miter++) {
        if ((imu_cur.time > endtime) || imufile.isEof()) {
            break;
        }

        // 加入IMU数据
        // Add new imu data to preintegration
        preintegrationlist.back()->addNewImu(imu_cur);

        // std::cout << "preintegrationlist[-1].imu_buffer.size: " << preintegrationlist.back()->imuBuffer().size() << std::endl;
        // std::cout << "imu_cur.time: " << imu_cur.time << ", imu_cur.dt: " << imu_cur.dt << ", imu_cur.gyr: " << imu_cur.gyr.transpose()
        //           << ", imu_cur.acc: " << imu_cur.acc.transpose() << std::endl;

        imu_pre = imu_cur;
        imu_cur = imufile.next();

        // state_curr                               = preintegrationlist.back()->currentState();
        // std::cout << miter << "==================================" << std::endl;
        // std::cout << "state_curr.time: " << state_curr.time << std::endl;
        // std::cout << "state_curr.p: " << state_curr.p.transpose() << std::endl;
        // std::cout << "state_curr.v: " << state_curr.v.transpose() << std::endl;
        // std::cout << "state_curr.q matrix: " << state_curr.q.toRotationMatrix() << std::endl;

        if (imu_cur.time > sow) {
            // 当前IMU数据时间等于GNSS数据时间, 读取新的GNSS
            // add GNSS and read new GNSS
            // std::cout << "sow: " << sow << std::endl;
            // std::cout << "gnss.time: " << gnss.time << std::endl;
            if (fabs(gnss.time - sow) < MINIMUM_INTERVAL) {
                gnsslist.push_back(gnss);

                gnss = gnssfile.next();

                if (gnssfile.isEof()) {
                    gnss.time = 0;
                }

                // std::cout << "---------------flash gnss---------------" << std::endl;
                // std::cout << "gnss.time:" << gnss.time << std::endl;
                // std::cout << "gnsslist.size = " << gnsslist.size() << std::endl;
                // std::cout << "gnss.time: " << gnss.time << ", gnss.xyz: " << gnss.xyz.transpose() << std::endl;
            }

            // IMU内插处理
            // IMU interpolation
            int isneed = isNeedInterpolation(imu_pre, imu_cur, sow);

            // std::cout << "imu_pre.time: " << imu_pre.time << ", imu_pre.dt: " << imu_pre.dt << ", imu_pre.gyr: " << imu_pre.gyr.transpose() << ", imu_pre.acc: " << imu_pre.acc.transpose() << std::endl;
            // std::cout << "imu_cur.time: " << imu_cur.time << ", imu_cur.dt: " << imu_cur.dt << ", imu_cur.gyr: " << imu_cur.gyr.transpose() << ", imu_cur.acc: " << imu_cur.acc.transpose() << std::endl;
            // std::cout << "sow: " << sow << ", isneed: " << isneed << std::endl;

            if (isneed == -1) {
                // std::cout << "Lack of IMU data for interpolation" << std::endl;
            } else if (isneed == 1) {
                preintegrationlist.back()->addNewImu(imu_cur);

                imu_pre = imu_cur;
                imu_cur = imufile.next();
            } else if (isneed == 2) {
                imuInterpolation(imu_cur, imu_pre, imu_cur, sow);
                preintegrationlist.back()->addNewImu(imu_pre);
            }

            // 下一个积分节点
            // next time node
            timelist.push_back(sow);
            sow += INTEGRATION_LENGTH;

            // 当前整秒状态加入到滑窗中
            state_curr                               = preintegrationlist.back()->currentState();
            statelist[preintegrationlist.size()]     = state_curr;
            statedatalist[preintegrationlist.size()] = Preintegration::stateToData(state_curr, preintegration_options);

            // std::cout << "preintegrationlist.size=" << preintegrationlist.size() << std::endl;
            // std::cout << "state_curr.time: " << state_curr.time << std::endl;
            // std::cout << "state_curr.p: " << state_curr.p.transpose() << std::endl;
            // std::cout << "state_curr.q xyzw: " << state_curr.q.coeffs().transpose() << std::endl;
            // std::cout << "state_curr.q matrix: " << state_curr.q.toRotationMatrix() << std::endl;
            // std::cout << "state_curr.v: " << state_curr.v.transpose() << std::endl;
            // std::cout << "state_curr.bg: " << state_curr.bg.transpose() << std::endl;
            // std::cout << "state_curr.ba: " << state_curr.ba.transpose() << std::endl;

            // 构建优化问题
            // std::cout << "sow: " << sow << std::endl; 
            // std::cout << "gnss.time: " << gnss.time << std::endl;
            // std::cout << "gnss_list.size: " << gnsslist.size() << std::endl;
            // std::cout << "preintegration_list.size: " << preintegrationlist.size() << std::endl;
            // construct optimization problem
            {
                ceres::Problem::Options problem_options;
                problem_options.enable_fast_removal = true;

                ceres::Problem problem(problem_options);
                ceres::Solver solver;
                ceres::Solver::Summary summary;
                ceres::Solver::Options options;
                options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
                options.linear_solver_type         = ceres::SPARSE_NORMAL_CHOLESKY;
                options.num_threads                = 4;

                // 参数块
                // add parameter blocks
                for (size_t k = 0; k <= preintegrationlist.size(); k++) {
                    // 位姿
                    // 将位置、姿态、速度、零偏、里程计比例因子添加到优化的参数块中
                    ceres::Manifold *manifold = new PoseManifold();
                    // 待优化的位置（xyz）姿态（四元数）
                    problem.AddParameterBlock(statedatalist[k].pose, Preintegration::numPoseParameter(), manifold);

                    // 待优化的速度，零偏，里程计比例因子
                    problem.AddParameterBlock(statedatalist[k].mix,
                                              Preintegration::numMixParameter(preintegration_options));
                    
                    // std::cout << "statedatalist[" << k << "].pose: " << statedatalist[k].pose[0] << ", " << statedatalist[k].pose[1] << ", " << statedatalist[k].pose[2] << ", "
                    //         << statedatalist[k].pose[3] << ", " << statedatalist[k].pose[4] << ", " << statedatalist[k].pose[5] << ", " << statedatalist[k].pose[6] << std::endl;

                    // std::cout << "statedatalist[" << k << "].mix: " << statedatalist[k].mix[0] << ", " << statedatalist[k].mix[1] << ", " << statedatalist[k].mix[2] << ", "
                    //           << statedatalist[k].mix[3] << ", " << statedatalist[k].mix[4] << ", " << statedatalist[k].mix[5] << ", " << statedatalist[k].mix[6] << ", "
                    //           << statedatalist[k].mix[7] << ", " << statedatalist[k].mix[8] << std::endl;
                }

                // std::cout << "preintegrationlist.size: " << preintegrationlist.size() << std::endl;

                // GNSS残差
                // GNSS factors
                int index = 0;

                ceres::LossFunction *loss_function = new ceres::HuberLoss(1.0);
                // std::vector<std::pair<double, ceres::ResidualBlockId>> gnss_residualblock_id;
                for (const auto &gnss : gnsslist) {
                    auto factor = new GnssFactor(gnss, antlever);
                    // std::cout << "gnss.time: " << gnss.time << ", gnss.xyz: " << gnss.xyz.transpose() << std::endl;
                    for (size_t i = index; i <= preintegrationlist.size(); ++i) {
                        if (fabs(gnss.time - timelist[i]) < MINIMUM_INTERVAL) {
                            auto id = problem.AddResidualBlock(factor, loss_function, statedatalist[i].pose);
                            // auto id = problem.AddResidualBlock(factor, nullptr, statedatalist[i].pose);
                            // gnss_residualblock_id.push_back(std::make_pair(gnss.time, id));
                            index++;
                            break;
                        }
                    }
                }

                // std::cout << "gnsslist.size: " << gnsslist.size() << std::endl;
                // std::cout << "preintegrationlist.size: " << preintegrationlist.size() << std::endl;

                // 预积分残差
                // preintegration factors
                for (size_t k = 0; k < preintegrationlist.size(); k++) {
                    auto factor = new PreintegrationFactor(preintegrationlist[k]);
                    problem.AddResidualBlock(factor, nullptr, statedatalist[k].pose, statedatalist[k].mix,
                                             statedatalist[k + 1].pose, statedatalist[k + 1].mix);

                    // std::cout << "pose[" << k << "]: " << statedatalist[k].pose[0] << ", " << statedatalist[k].pose[1] << ", " << statedatalist[k].pose[2] << ", "
                    //           << statedatalist[k].pose[3] << ", " << statedatalist[k].pose[4] << ", " << statedatalist[k].pose[5] << ", " << statedatalist[k].pose[6] << std::endl;
                    // std::cout << "mix[" << k << "]: " << statedatalist[k].mix[0] << ", " << statedatalist[k].mix[1] << ", " << statedatalist[k].mix[2] << ", "
                    //             << statedatalist[k].mix[3] << ", " << statedatalist[k].mix[4] << ", " << statedatalist[k].mix[5] << ", " << statedatalist[k].mix[6] << ", "
                    //             << statedatalist[k].mix[7] << ", " << statedatalist[k].mix[8] << std::endl;
                    
                    // std::cout << "pose[" << k+1 << "]: " << statedatalist[k+1].pose[0] << ", " << statedatalist[k+1].pose[1] << ", " << statedatalist[k+1].pose[2] << ", "
                    //           << statedatalist[k+1].pose[3] << ", " << statedatalist[k+1].pose[4] << ", " << statedatalist[k+1].pose[5] << ", " << statedatalist[k+1].pose[6] << std::endl;
                    // std::cout << "mix[" << k+1 << "]: " << statedatalist[k+1].mix[0] << ", " << statedatalist[k+1].mix[1] << ", " << statedatalist[k+1].mix[2] << ", "
                    //             << statedatalist[k+1].mix[3] << ", " << statedatalist[k+1].mix[4] << ", " << statedatalist[k+1].mix[5] << ", " << statedatalist[k+1].mix[6] << ", "
                    //             << statedatalist[k+1].mix[7] << ", " << statedatalist[k+1].mix[8] << std::endl;
                }

                // 第一段优化
                // 求解最小二乘
                // solve the Least-Squares problem
                options.max_num_iterations = num_iterations;
                // options.max_num_iterations = num_iterations;
                solver.Solve(options, &problem, &summary);

                // 输出进度
                // output the percentage
                int percent            = ((int) sow - starttime) * 100 / (endtime - starttime);
                static int lastpercent = 0;
                if (abs(percent - lastpercent) >= 1) {
                    lastpercent = percent;
                    std::cout << "Percentage: " << std::setw(3) << percent << "%\r";
                    flush(std::cout);
                }
            }

            // std::cout << "preintegrationlist.size =" << preintegrationlist.size() << std::endl;
            // std::cout << "windows =" << windows << std::endl;
            if (preintegrationlist.size() == static_cast<size_t>(windows)) {
                // 滑窗处理
                // sliding window
                {
                    // std::cout << miter << "------------------ Sliding Window ------------------" << std::endl;
                    // std::cout << "gnsslist.size = " << gnsslist.size() << std::endl;
                    // if(miter == 6417){
                    //     std::cout << "debug here!" << std::endl;
                    // }
                    if (lround(timelist[0]) == lround(gnsslist[0].time)) {
                        // std::cout << "before pop gnsslist.size = " << gnsslist.size() << std::endl;
                        gnsslist.pop_front();
                        // std::cout << "after pop gnsslist.size = " << gnsslist.size() << std::endl;
                        ;
                    }
                    timelist.pop_front();
                    preintegrationlist.pop_front();

                    for (int k = 0; k < windows; k++) {
                        statedatalist[k] = statedatalist[k + 1];
                        statelist[k]     = Preintegration::stateFromData(statedatalist[k], preintegration_options);
                    }
                    statelist[windows] = Preintegration::stateFromData(statedatalist[windows], preintegration_options);
                    state_curr         = statelist[windows];
                }
            } else {
                state_curr =
                    Preintegration::stateFromData(statedatalist[preintegrationlist.size()], preintegration_options);
            }

            // write result
            writeNavResult(*timelist.rbegin(), station_origin, state_curr, navfile, errfile);

            // 新建立新的预积分
            // build a new preintegration object
            preintegrationlist.emplace_back(
                Preintegration::createPreintegration(parameters, imu_pre, state_curr, preintegration_options));
        } else {
            auto integration = *preintegrationlist.rbegin();
            writeNavResult(integration->endTime(), station_origin, integration->currentState(), navfile, errfile);
        }
    }

    navfile.close();
    errfile.close();
    imufile.close();
    gnssfile.close();

    auto te = absl::Now();
    std::cout << std::endl << std::endl << "Cost " << absl::ToDoubleSeconds(te - ts) << " s in total" << std::endl;

    return 0;
}

void writeNavResult(double time, const Vector3d &origin, const IntegrationState &state, FileSaver &navfile,
                    FileSaver &errfile) {
    vector<double> result;

    // Vector3d pos = Earth::local2global(origin, state.p);
    Vector3d pos = state.p;
    // pos.segment(0, 2) *= R2D;
    Vector3d att = Rotation::quaternion2euler(state.q) * R2D;
    Vector3d vel = state.v;
    Vector3d bg  = state.bg * R2D * 3600;
    Vector3d ba  = state.ba * 1e5;

    {
        result.clear();

        result.push_back(0);
        result.push_back(time);
        result.push_back(pos[0]);
        result.push_back(pos[1]);
        result.push_back(pos[2]);
        result.push_back(vel[0]);
        result.push_back(vel[1]);
        result.push_back(vel[2]);
        result.push_back(att[0]);
        result.push_back(att[1]);
        result.push_back(att[2]);
        navfile.dump(result);
    }

    {
        result.clear();

        result.push_back(time);
        result.push_back(bg[0]);
        result.push_back(bg[1]);
        result.push_back(bg[2]);
        result.push_back(ba[0]);
        result.push_back(ba[1]);
        result.push_back(ba[2]);
        // result.push_back(state.sodo);
        errfile.dump(result);
    }
}

void imuInterpolation(const IMU &imu01, IMU &imu00, IMU &imu11, double mid) {
    double time = mid;

    double scale = (imu01.time - time) / imu01.dt;
    IMU buff     = imu01;

    imu00.time   = time;
    imu00.dt     = buff.dt - (buff.time - time);
    imu00.gyr = buff.gyr * (1 - scale);
    imu00.acc   = buff.acc * (1 - scale);
    // imu00.odovel = buff.odovel * (1 - scale);

    imu11.time   = buff.time;
    imu11.dt     = buff.time - time;
    imu11.gyr = buff.gyr * scale;
    imu11.acc   = buff.acc * scale;
    // imu11.odovel = buff.odovel * scale;
}

int isNeedInterpolation(const IMU &imu0, const IMU &imu1, double mid) {
    double time = mid;

    if (imu0.time < time && imu1.time > time) {
        double dt = time - imu0.time;

        // 前一个历元接近
        // close to the first epoch
        if (dt < 0.0001) {
            return -1;
        }

        // 后一个历元接近
        // close to the second epoch
        dt = imu1.time - time;
        if (dt < 0.0001) {
            return 1;
        }

        // 需内插
        // need interpolation
        return 2;
    }

    return 0;
}

bool readGNSSStartEndTime(const std::string& gnsspath, int& start_time, int& end_time) {
    std::ifstream file(gnsspath);
    if (!file.is_open()) {
        std::cerr << "无法打开 GNSS 文件: " << gnsspath << std::endl;
        return false;
    }

    std::vector<double> timestamps;
    std::string line;

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;

        std::istringstream ss(line);
        double timestamp;
        ss >> timestamp;

        timestamps.push_back(timestamp);
    }

    file.close();

    if (timestamps.size() < 3) {  // 至少要有3行才能取第2行和倒数第2行
        std::cerr << "数据行不足，无法提取起止时间。" << std::endl;
        return false;
    }

    start_time = static_cast<int>(timestamps[1]);                           // 第二行
    end_time = static_cast<int>(timestamps[timestamps.size() - 2]);         // 倒数第二行

    return true;
}
