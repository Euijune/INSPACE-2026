#pragma once

#include <cmath>
#include <Eigen/Geometry>

namespace h702 {
using Jacobian = Eigen::Matrix<double, 3, 6>;

inline double wrap(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

inline Eigen::Vector3d observation(const Eigen::Vector3d& imu_position,
                                   const Eigen::Matrix3d& map_to_imu,
                                   const Eigen::Vector3d& camera_in_imu) {
  const Eigen::Matrix3d imu_to_map = map_to_imu.transpose();
  const Eigen::Vector3d camera_position = imu_position + imu_to_map * camera_in_imu;
  return {camera_position.x(), camera_position.y(),
          std::atan2(imu_to_map(1, 0), imu_to_map(0, 0))};
}

inline Eigen::Vector3d residual(const Eigen::Vector3d& measured,
                                const Eigen::Vector3d& predicted) {
  Eigen::Vector3d error = measured - predicted;
  error.z() = wrap(error.z());
  return error;
}

inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d result;
  result << 0., -v.z(), v.y(), v.z(), 0., -v.x(), -v.y(), v.x(), 0.;
  return result;
}

inline Jacobian measurement_jacobian(const Eigen::Matrix3d& map_to_imu,
                                     const Eigen::Vector3d& camera_in_imu) {
  const Eigen::Matrix3d imu_to_map = map_to_imu.transpose();
  const auto x_axis = imu_to_map.col(0);
  const double norm_squared = x_axis.head<2>().squaredNorm();
  const Eigen::RowVector3d yaw_gradient(-x_axis.y(), x_axis.x(), 0.);
  Jacobian H = Jacobian::Zero();
  // OpenVINS uses exp(-dtheta) R for the global-to-IMU rotation.
  H.topLeftCorner<2, 3>() = (-imu_to_map * skew(camera_in_imu)).topRows<2>();
  H.block<2, 2>(0, 3).setIdentity();
  H.block<1, 3>(2, 0) = -yaw_gradient * imu_to_map *
                        skew(Eigen::Vector3d::UnitX()) / norm_squared;
  return H;
}
}
