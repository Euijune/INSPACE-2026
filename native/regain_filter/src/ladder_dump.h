#pragma once

#include <ostream>
#include "inflation.h"

namespace regain {
template<class Derived>
void dump_matrix(std::ostream& out, const Eigen::MatrixBase<Derived>& matrix) {
  for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    for (Eigen::Index col = 0; col < matrix.cols(); ++col)
      out << matrix(row, col) << ' ';
  out << '\n';
}

inline void dump_ladder_state(std::ostream& out, const ov_msckf::State& state,
                              const Eigen::MatrixXd& prior) {
  out << prior.rows() << ' ' << state._imu->q()->id() << ' ' << state._imu->p()->id() << ' '
      << state._imu->v()->id() << ' ' << state._imu->bg()->id() << ' ' << state._imu->ba()->id()
      << ' ' << state._clones_IMU.size() << ' ' << state._features_SLAM.size() << '\n';
  const bool fej = state._options.do_fej;
  dump_matrix(out, fej ? state._imu->Rot_fej() : state._imu->Rot());
  dump_matrix(out, fej ? state._imu->pos_fej() : state._imu->pos());
  dump_matrix(out, fej ? state._imu->vel_fej() : state._imu->vel());
  for (const auto& entry : state._clones_IMU) {
    const auto& clone = entry.second;
    out << clone->q()->id() << ' ' << clone->p()->id() << '\n';
    dump_matrix(out, fej ? clone->Rot_fej() : clone->Rot());
    dump_matrix(out, fej ? clone->pos_fej() : clone->pos());
  }
  for (const auto& entry : state._features_SLAM) {
    out << entry.second->id() << '\n';
    dump_matrix(out, entry.second->get_xyz(fej));
  }
  dump_matrix(out, prior);
}
}  // namespace regain
