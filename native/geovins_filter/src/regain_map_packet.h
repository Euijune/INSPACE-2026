#pragma once

#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "state/StateHelper.h"

namespace geovins {

// REGAIN on GeoVINS† map packets. One map packet is the G command of one matching request; a K command for the same
// capture may already have finished delayed registrations of that request, so they are counted with the G packet.
// When a packet had at least one registration or absolute-position test and every test was rejected, the covariance
// grows by q B B^T, where B moves the east/north position of the IMU, of every clone and of every global landmark
// together (the shared horizontal translation). q follows the REGAIN scale rule with the horizontal cap c = 5 m:
//   b = max(1, min(2, c^2 / lambda_max(P_EN))),  q = (b - 1) tr(P_EN) / 2   (P_EN: IMU east/north covariance).
// Relative positions keep their covariance. GEOVINS_REGAIN_INFLATION=1 enables the inflation; GEOVINS_PACKET_TRACE=1
// (implied by the former) writes one row per packet to <input>/regain_map_packets.csv.
class RegainMapPacket {
public:
  explicit RegainMapPacket(const std::string& directory) {
    enabled_ = flag("GEOVINS_REGAIN_INFLATION");
    if (!enabled_ && !flag("GEOVINS_PACKET_TRACE")) return;
    trace.open(directory + "/regain_map_packets.csv");
    if (!trace) throw std::runtime_error("cannot open REGAIN map packet trace");
    trace << "capture_s,state_s,points,registration_accepted,registration_rejected,"
             "position_accepted,position_rejected,eligible,expanded,q_m2,b,"
             "horizontal_var_before,horizontal_var_after,relative_cov_max_delta_m2\n"
          << std::setprecision(17);
  }

  bool enabled() const { return enabled_; }
  int expansions() const { return expansions_; }

  template <class Stats>
  void keyframe(double capture, const Stats& before, const Stats& after) {
    if (!trace.is_open()) return;
    keyframe_stamp = capture;
    keyframe_accepted = after.initialized - before.initialized;
    keyframe_rejected = after.init_rejected - before.init_rejected;
  }

  template <class Stats>
  void finish(double capture, int points, const Stats& before, const Stats& after,
              const std::shared_ptr<ov_msckf::State>& state) {
    if (!trace.is_open()) return;
    const auto registration_accepted = after.initialized - before.initialized
        + (keyframe_stamp == capture ? keyframe_accepted : 0);
    const auto registration_rejected = after.init_rejected - before.init_rejected
        + (keyframe_stamp == capture ? keyframe_rejected : 0);
    keyframe_stamp = std::numeric_limits<double>::quiet_NaN();
    const auto position_accepted = after.position_ok - before.position_ok;
    const auto position_rejected = after.position_rejected - before.position_rejected;
    const bool eligible = registration_rejected + position_rejected > 0
                       && registration_accepted + position_accepted == 0;
    double q = 0, factor = 1, prior_variance = 0, posterior_variance = 0, relative_delta = 0;
    if (eligible && enabled_) {
      const int imu = state->_imu->p()->id();
      const Eigen::MatrixXd prior = ov_msckf::StateHelper::get_full_covariance(state);
      const Eigen::Matrix2d horizontal = prior.block<2, 2>(imu, imu);
      prior_variance = Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(
          horizontal, Eigen::EigenvaluesOnly).eigenvalues().maxCoeff();
      posterior_variance = prior_variance;
      if (std::isfinite(prior_variance) && prior_variance >= 0) {
        const double cap = 25.0;
        factor = prior_variance == 0 ? 2.0
              : std::max(1.0, std::min(2.0, cap / prior_variance));
        q = (factor - 1) * horizontal.trace() / 2;
        if (q > 0) {
          Eigen::Matrix<double, Eigen::Dynamic, 2> basis(prior.rows(), 2);
          basis.setZero();
          std::vector<int> cartesian{imu};
          basis.block<2, 2>(imu, 0).setIdentity();
          for (const auto& clone : state->_clones_IMU) {
            const int id = clone.second->p()->id();
            cartesian.push_back(id);
            basis.block<2, 2>(id, 0).setIdentity();
          }
          using Representation = ov_type::LandmarkRepresentation;
          for (const auto& entry : state->_features_SLAM) {
            const auto& point = entry.second;
            const int id = point->id();
            const auto rep = point->_feat_representation;
            if (rep == Representation::GLOBAL_3D) {
              cartesian.push_back(id);
              basis.block<2, 2>(id, 0).setIdentity();
            } else if (rep == Representation::GLOBAL_FULL_INVERSE_DEPTH) {
              const Eigen::Vector3d xyz = point->get_xyz(state->_options.do_fej);
              const double radius = xyz.norm();
              const double xy = xyz.head<2>().norm();
              const Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
              basis.row(id) = up.cross(xyz).head<2>().transpose() / (xy * xy);
              basis.row(id + 1) = xyz.z() * xyz.head<2>().transpose() / (xy * radius * radius);
              basis.row(id + 2) = -xyz.head<2>().transpose() / (radius * radius * radius);
            }
          }
          if (basis.allFinite()) {
            Eigen::MatrixXd posterior = prior + q * basis * basis.transpose();
            posterior = (0.5 * (posterior + posterior.transpose())).eval();
            auto block = std::make_shared<ov_type::Vec>(posterior.rows());
            block->set_local_id(0);
            ov_msckf::StateHelper::set_initial_covariance(state, posterior, {block});
            for (const int id : cartesian) {
              const Eigen::Matrix2d before_relative = prior.block<2, 2>(imu, imu) + prior.block<2, 2>(id, id)
                  - prior.block<2, 2>(imu, id) - prior.block<2, 2>(id, imu);
              const Eigen::Matrix2d after_relative = posterior.block<2, 2>(imu, imu) + posterior.block<2, 2>(id, id)
                  - posterior.block<2, 2>(imu, id) - posterior.block<2, 2>(id, imu);
              relative_delta = std::max(relative_delta, (after_relative - before_relative).cwiseAbs().maxCoeff());
            }
            posterior_variance += q;
            expansions_++;
          } else {
            q = 0;
          }
        }
      }
    }
    trace << capture << ',' << state->_timestamp << ',' << points << ','
          << registration_accepted << ',' << registration_rejected << ','
          << position_accepted << ',' << position_rejected << ','
          << eligible << ',' << (q > 0) << ',' << q << ',' << factor << ','
          << prior_variance << ',' << posterior_variance << ',' << relative_delta << '\n';
  }

private:
  static bool flag(const char* name) {
    const char* value = std::getenv(name);
    return value && std::string(value) == "1";
  }

  std::ofstream trace;
  bool enabled_ = false;
  int expansions_ = 0;
  double keyframe_stamp = std::numeric_limits<double>::quiet_NaN();
  size_t keyframe_accepted = 0;
  size_t keyframe_rejected = 0;
};

}  // namespace geovins
