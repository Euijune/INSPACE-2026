#pragma once

#include "state/State.h"

namespace regain {

enum class Inflation {
  Off, None, Fut, FutCapped, Independent, Shared, SharedNoLandmarks, SharedVertical, SharedTimeout,
  Full, WithoutM5, WithoutM5M2, M1M4, WithoutM1
};

struct Expansion {
  // An empty matrix means that the input covariance is retained.
  Eigen::MatrixXd posterior;
  double horizontal_added = 0;
  double translation_variance = 0;
  double yaw_added = 0;
  double fut_factor = 1;
  unsigned position_components_limited = 0;
  bool horizontal_capped = false;
  bool fut_cancelled = false;
};

using GaugeBasis = Eigen::Matrix<double, Eigen::Dynamic, 3>;
GaugeBasis gauge_basis(const ov_msckf::State& state, Eigen::Index size);
Expansion expand(const ov_msckf::State& state, const Eigen::MatrixXd& prior,
                 Inflation mode, double horizontal_cap_m);
unsigned ladder_components(Inflation mode);
Eigen::VectorXd vertical_basis(const ov_msckf::State& state, Eigen::Index size);
Expansion expand_ladder(const ov_msckf::State& state, const Eigen::MatrixXd& prior,
                        unsigned components, double horizontal_cap_m);
void install_covariance(const std::shared_ptr<ov_msckf::State>& state,
                        const Eigen::MatrixXd& covariance);

}  // namespace regain
