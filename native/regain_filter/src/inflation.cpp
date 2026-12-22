#include "inflation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <Eigen/Eigenvalues>
#include "position_yaw.h"
#include "state/StateHelper.h"

namespace regain {
namespace {

using FeatureRep = ov_type::LandmarkRepresentation;
const Eigen::Vector3d up = Eigen::Vector3d::UnitZ();

void translation_rows(GaugeBasis& basis, int id) {
  basis.block<2, 2>(id, 0).setIdentity();
}

Eigen::Matrix3d global_inverse_depth_jacobian(const Eigen::Vector3d& position) {
  // Rows are the gradients of (atan2(y,x), acos(z/||p||), 1/||p||).
  const double rho_xy = position.head<2>().norm();
  const double radius = position.norm();
  const Eigen::Vector3d tangential = up.cross(position);
  Eigen::Matrix3d jacobian;
  jacobian.row(0) = tangential.transpose() / (rho_xy * rho_xy);
  jacobian.row(1) =
      (position.z() * position - radius * radius * up).transpose() / (rho_xy * radius * radius);
  jacobian.row(2) = -position.transpose() / (radius * radius * radius);
  return jacobian;
}

GaugeBasis ablation_translation_basis(const ov_msckf::State& state, Eigen::Index size,
                                      bool vertical) {
  GaugeBasis basis = GaugeBasis::Zero(size, 3);
  basis.block<3, 3>(state._imu->p()->id(), 0).setIdentity();
  for (const auto& clone : state._clones_IMU)
    basis.block<3, 3>(clone.second->p()->id(), 0).setIdentity();
  if (!vertical) {
    basis.col(2).setZero();
    return basis;
  }
  for (const auto& entry : state._features_SLAM) {
    const auto& feature = entry.second;
    const auto rep = feature->_feat_representation;
    if (rep == FeatureRep::GLOBAL_3D)
      basis.block<3, 3>(feature->id(), 0).setIdentity();
    else if (rep == FeatureRep::GLOBAL_FULL_INVERSE_DEPTH)
      basis.block<3, 3>(feature->id(), 0) =
          global_inverse_depth_jacobian(feature->get_xyz(state._options.do_fej));
    // Anchor-relative landmark coordinates are invariant under world translation.
  }
  return basis;
}

double horizontal_variance(const Eigen::MatrixXd& covariance, int id) {
  const Eigen::Matrix2d horizontal = covariance.block<2, 2>(id, id);
  return Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(horizontal, Eigen::EigenvaluesOnly)
      .eigenvalues().maxCoeff();
}

Eigen::RowVector3d yaw_gradient(const ov_msckf::State& state) {
  const auto rotation = state._options.do_fej ? state._imu->Rot_fej() : state._imu->Rot();
  if (rotation.row(0).head<2>().squaredNorm() <= 1e-12)
    return Eigen::RowVector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  return h702::measurement_jacobian(rotation, Eigen::Vector3d::Zero()).block<1, 3>(2, 0);
}

double yaw_variance(const Eigen::MatrixXd& covariance, int id, const Eigen::RowVector3d& gradient) {
  return (gradient * covariance.block<3, 3>(id, id) * gradient.transpose()).value();
}

double permitted_factor(double variance, double cap_squared) {
  if (variance == 0)
    return 2.0;
  return variance >= cap_squared ? 1.0 : std::min(2.0, cap_squared / variance);
}

bool cap_reached(double variance, double cap_squared) {
  // Report equality at the limit even if the eigensolver rounded down by a few ulps.
  return variance >= cap_squared * (1.0 - 8.0 * std::numeric_limits<double>::epsilon());
}

Eigen::MatrixXd scale_with_position_cap(const ov_msckf::State& state, const Eigen::MatrixXd& prior,
                                        double factor, double cap_m, unsigned& limited_components) {
  const double variance_cap = cap_m * cap_m;
  const double variance_before_limiting = variance_cap / factor;
  Eigen::VectorXd relative_scale = Eigen::VectorXd::Ones(prior.rows());
  Eigen::VectorXd diagonal = factor * prior.diagonal();
  const auto cap_position = [&](int id) {
    for (int axis = 0; axis < 3; ++axis) {
      const int index = id + axis;
      const double variance = prior(index, index);
      if (variance > variance_before_limiting) {
        diagonal(index) = std::max(variance, variance_cap);
        relative_scale(index) = std::sqrt((diagonal(index) / variance) / factor);
        limited_components += relative_scale(index) < 1.0;
      }
    }
  };
  cap_position(state._imu->p()->id());
  for (const auto& clone : state._clones_IMU)
    cap_position(clone.second->p()->id());
  for (const auto& feature : state._features_SLAM) {
    // GLOBAL_3D is the landmark representation with per-axis positions in meters.
    if (feature.second->_feat_representation == FeatureRep::GLOBAL_3D)
      cap_position(feature.second->id());
  }
  // Factor out b so unconstrained entries match the reference FUT arithmetic.
  Eigen::MatrixXd updated = factor * (relative_scale.asDiagonal() * prior * relative_scale.asDiagonal());
  updated.diagonal() = diagonal;
  return updated;
}

}  // namespace

GaugeBasis gauge_basis(const ov_msckf::State& state, Eigen::Index size) {
  GaugeBasis basis = GaugeBasis::Zero(size, 3);
  const bool fej = state._options.do_fej;
  const Eigen::Vector3d pivot = fej ? state._imu->pos_fej() : state._imu->pos();
  const auto add_pose = [&](const std::shared_ptr<ov_type::PoseJPL>& pose) {
    const Eigen::Vector3d position = fej ? pose->pos_fej() : pose->pos();
    const Eigen::Matrix3d rotation = fej ? pose->Rot_fej() : pose->Rot();
    basis.block<3, 1>(pose->q()->id(), 2) = rotation * up;
    translation_rows(basis, pose->p()->id());
    basis.block<3, 1>(pose->p()->id(), 2) = up.cross(position - pivot);
  };
  add_pose(state._imu->pose());
  const Eigen::Vector3d velocity = fej ? state._imu->vel_fej() : state._imu->vel();
  basis.block<3, 1>(state._imu->v()->id(), 2) = up.cross(velocity);
  for (const auto& clone : state._clones_IMU)
    add_pose(clone.second);

  for (const auto& entry : state._features_SLAM) {
    const auto& feature = entry.second;
    const auto rep = feature->_feat_representation;
    if (FeatureRep::is_relative_representation(rep))
      continue;

    const int id = feature->id();
    const Eigen::Vector3d position = feature->get_xyz(fej);
    const Eigen::Vector3d yaw_displacement = up.cross(position - pivot);
    if (rep == FeatureRep::GLOBAL_3D) {
      translation_rows(basis, id);
      basis.block<3, 1>(id, 2) = yaw_displacement;
    } else if (rep == FeatureRep::GLOBAL_FULL_INVERSE_DEPTH) {
      const Eigen::Matrix3d parameter_jacobian = global_inverse_depth_jacobian(position);
      basis.block<3, 2>(id, 0) = parameter_jacobian.leftCols<2>();
      basis.block<3, 1>(id, 2) = parameter_jacobian * yaw_displacement;
    }
  }
  return basis;
}

Expansion expand(const ov_msckf::State& state, const Eigen::MatrixXd& prior,
                 Inflation mode, double horizontal_cap_m) {
  if (const unsigned components = ladder_components(mode))
    return expand_ladder(state, prior, components, horizontal_cap_m);
  Expansion result;
  const int pos_id = state._imu->p()->id();
  const double cap_h = horizontal_cap_m * horizontal_cap_m;
  const double before_h = horizontal_variance(prior, pos_id);
  result.horizontal_capped = cap_reached(before_h, cap_h);
  if (mode == Inflation::None || mode == Inflation::Off || !std::isfinite(before_h) || before_h < 0)
    return result;

  const double factor = permitted_factor(before_h, cap_h);
  if (factor == 1)
    return result;
  const double pos_trace = prior.block<2, 2>(pos_id, pos_id).trace();
  const double translation_variance = (factor - 1) * pos_trace / 2;
  Eigen::MatrixXd updated;
  const bool fut = mode == Inflation::Fut || mode == Inflation::FutCapped;
  if (fut) {
    if (mode == Inflation::Fut) {
      updated = factor * prior;
    } else {
      updated = scale_with_position_cap(state, prior, factor, horizontal_cap_m, result.position_components_limited);
    }
    updated = (0.5 * (updated + updated.transpose())).eval();
    if (!updated.allFinite()) {
      result.fut_cancelled = true;
      return result;
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigenvalues(updated, Eigen::EigenvaluesOnly);
    // A freshly cloned pose has a structural nullspace. Reject a materially
    // negative eigenvalue relative to the scale of the symmetrized matrix.
    const double eigenvalue_floor = -1e-9 * updated.diagonal().maxCoeff();
    if (eigenvalues.info() != Eigen::Success || eigenvalues.eigenvalues().minCoeff() < eigenvalue_floor) {
      result.fut_cancelled = true;
      return result;
    }
    result.fut_factor = factor;
    // Keep the existing wire field as telemetry. Yaw never limits the factor.
    result.yaw_added = (factor - 1) * yaw_variance(prior, state._imu->q()->id(), yaw_gradient(state));
  } else if (mode == Inflation::SharedNoLandmarks || mode == Inflation::SharedVertical) {
    const bool vertical = mode == Inflation::SharedVertical;
    const GaugeBasis translation = ablation_translation_basis(state, prior.rows(), vertical);
    if (!translation.allFinite())
      return result;
    updated = prior;
    if (vertical)
      updated.noalias() += translation_variance * translation * translation.transpose();
    else
      updated.noalias() += translation_variance * translation.leftCols<2>() * translation.leftCols<2>().transpose();
    updated = (0.5 * (updated + updated.transpose())).eval();
  } else {
    const auto basis = gauge_basis(state, prior.rows());
    const auto translation = basis.leftCols<2>();
    if (!translation.allFinite())
      return result;
    updated = prior;
    if (mode == Inflation::Independent) {
      const auto add_block = [&](int id, int size) {
        const auto local = translation.middleRows(id, size);
        updated.block(id, id, size, size).noalias() += translation_variance * local * local.transpose();
      };
      add_block(pos_id, 3);
      for (const auto& clone : state._clones_IMU)
        add_block(clone.second->p()->id(), 3);
      for (const auto& feature : state._features_SLAM)
        add_block(feature.second->id(), feature.second->size());
    } else {
      updated.noalias() += translation_variance * translation * translation.transpose();
    }
    updated = (0.5 * (updated + updated.transpose())).eval();
  }
  if (!updated.allFinite()) {
    result.fut_factor = 1;
    result.fut_cancelled = fut;
    return result;
  }

  result.horizontal_added = updated.block<2, 2>(pos_id, pos_id).trace() - pos_trace;
  if (!fut)
    result.translation_variance = translation_variance;
  result.horizontal_capped = cap_reached(horizontal_variance(updated, pos_id), cap_h);
  result.posterior = std::move(updated);
  return result;
}

void install_covariance(const std::shared_ptr<ov_msckf::State>& state,
                        const Eigen::MatrixXd& covariance) {
  auto block = std::make_shared<ov_type::Vec>(covariance.rows());
  block->set_local_id(0);
  ov_msckf::StateHelper::set_initial_covariance(state, covariance, {block});
}
}  // namespace regain
