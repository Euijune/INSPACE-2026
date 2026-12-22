#include "inflation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <Eigen/Eigenvalues>
#include "position_yaw.h"

namespace regain {
namespace {
constexpr unsigned m1 = 1u << 0;
constexpr unsigned m2 = 1u << 1;
constexpr unsigned m3 = 1u << 2;
constexpr unsigned m4 = 1u << 3;
constexpr unsigned m5 = 1u << 4;
constexpr unsigned all = m1 | m2 | m3 | m4 | m5;

double factor(double variance, double cap_squared) {
  if (!std::isfinite(variance) || variance < 0.0)
    throw std::runtime_error("Invalid variance in covariance expansion");
  return variance >= cap_squared ? 1.0 : std::min(2.0, cap_squared / variance);
}

Eigen::Matrix3d imu_euler_basis(const Eigen::Matrix3d& map_to_imu) {
  // Columns map roll, pitch and yaw changes of ZYX Euler angles to the
  // local attitude error of OpenVINS. Their yaw is held fixed for M5.
  const auto forward = map_to_imu.row(0);
  const double heading = std::atan2(forward.y(), forward.x());
  Eigen::Matrix3d basis;
  basis.col(0) = Eigen::Vector3d::UnitX();
  basis.col(1) = map_to_imu * Eigen::Vector3d(-std::sin(heading), std::cos(heading), 0.);
  basis.col(2) = map_to_imu.col(2);
  return basis;
}
}  // namespace

unsigned ladder_components(Inflation mode) {
  switch (mode) {
    case Inflation::Full: return all;
    case Inflation::WithoutM5: return all & ~m5;
    case Inflation::WithoutM5M2: return m1 | m3 | m4;
    case Inflation::M1M4: return m1 | m4;
    case Inflation::WithoutM1: return all & ~m1;
    default: return 0;
  }
}

Eigen::VectorXd vertical_basis(const ov_msckf::State& state, Eigen::Index size) {
  Eigen::VectorXd basis = Eigen::VectorXd::Zero(size);
  basis(state._imu->p()->id() + 2) = 1.0;
  for (const auto& clone : state._clones_IMU)
    basis(clone.second->p()->id() + 2) = 1.0;
  for (const auto& entry : state._features_SLAM) {
    const auto& feature = entry.second;
    if (feature->_feat_representation != ov_type::LandmarkRepresentation::GLOBAL_3D)
      throw std::runtime_error("Ladder expansion requires GLOBAL_3D landmarks");
    basis(feature->id() + 2) = 1.0;
  }
  return basis;
}

Expansion expand_ladder(const ov_msckf::State& state, const Eigen::MatrixXd& prior,
                        unsigned components, double horizontal_cap_m) {
  const int position = state._imu->p()->id();
  const int attitude = state._imu->q()->id();
  const Eigen::Matrix2d horizontal = prior.block<2, 2>(position, position);
  const double max_horizontal = horizontal.selfadjointView<Eigen::Lower>().eigenvalues().maxCoeff();
  const double cap_squared = horizontal_cap_m * horizontal_cap_m;
  const double b = factor(max_horizontal, cap_squared);
  const double q = (b - 1.) * horizontal.trace() / 2.;
  const double vertical = prior(position + 2, position + 2);
  const double q_up = std::max(0., std::min((b - 1.) * vertical, cap_squared - vertical));
  const auto rotation = state._options.do_fej ? state._imu->Rot_fej() : state._imu->Rot();
  const auto H = h702::measurement_jacobian(rotation, Eigen::Vector3d::Zero());
  const Eigen::RowVector3d j_yaw = H.block<1, 3>(2, 0);
  const Eigen::Matrix3d P_att = prior.block<3, 3>(attitude, attitude);
  const double yaw = (j_yaw * P_att * j_yaw.transpose()).value();
  constexpr double yaw_cap = 0.011635528346628864;  // 2 degrees / 3 in radians.
  const double q_yaw = (components & m3) ? (factor(yaw, yaw_cap * yaw_cap) - 1.) * yaw : 0.;

  const GaugeBasis basis = gauge_basis(state, prior.rows());
  const Eigen::VectorXd up = vertical_basis(state, prior.rows());
  Eigen::MatrixXd updated = prior;
  if (components & m1)
    updated.noalias() += q * basis.leftCols<2>() * basis.leftCols<2>().transpose();
  if (components & m2)
    updated.noalias() += q_up * up * up.transpose();
  if (components & m3)
    updated.noalias() += q_yaw * basis.col(2) * basis.col(2).transpose();
  if (components & m4) {
    for (const auto& clone : state._clones_IMU)
      updated.diagonal().segment<2>(clone.second->p()->id()).array() += q;
    for (const auto& entry : state._features_SLAM)
      updated.diagonal().segment<2>(entry.second->id()).array() += q;
  }
  if ((components & m5) && b > 1.) {
    for (const int id : {state._imu->v()->id(), state._imu->bg()->id(), state._imu->ba()->id()})
      updated.block<3, 3>(id, id) += (b - 1.) * prior.block<3, 3>(id, id);
    const Eigen::Matrix3d euler = imu_euler_basis(rotation);
    const Eigen::Matrix<double, 2, 3> to_tilt = euler.inverse().topRows<2>();
    const Eigen::Matrix2d tilt_covariance = to_tilt * P_att * to_tilt.transpose();
    const auto from_tilt = euler.leftCols<2>();
    updated.block<3, 3>(attitude, attitude).noalias() +=
        (b - 1.) * from_tilt * tilt_covariance * from_tilt.transpose();
  }

  Expansion result;
  result.horizontal_capped = max_horizontal >= cap_squared;
  result.translation_variance = (components & m1) ? q : 0.;
  result.horizontal_added = 2. * result.translation_variance;
  result.yaw_added = q_yaw;
  if (!updated.allFinite())
    throw std::runtime_error("Non-finite ladder covariance expansion");
  if ((updated.array() != prior.array()).any())
    result.posterior = (0.5 * (updated + updated.transpose())).eval();
  return result;
}
}  // namespace regain
