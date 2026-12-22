#include "position_process_noise.h"

#include <cmath>
#include <stdexcept>
#include <utility>
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"

namespace {

using State = ov_msckf::State;
using StateArg = std::shared_ptr<State>;
using Order = std::vector<std::shared_ptr<ov_type::Type>>;
using ov_msckf::Propagator;

double position_noise_rate = 0;

struct PendingPositionNoise {
  const State* state = nullptr;
  double variance = 0;
};
thread_local PendingPositionNoise pending_noise;

class PositionNoiseScope {
 public:
  PositionNoiseScope(const State* state, double variance)
      : previous_(std::exchange(pending_noise, {state, variance})) {}
  ~PositionNoiseScope() { pending_noise = previous_; }

 private:
  PendingPositionNoise previous_;
};

}  // namespace

void regain::set_position_process_noise(double q_m2_per_s) {
  position_noise_rate = q_m2_per_s;
}

#define REGAIN_STRING_IMPL(x) #x
#define REGAIN_STRING(x) REGAIN_STRING_IMPL(x)

void real_propagate_and_clone(Propagator*, StateArg, double)
    asm("__real_" REGAIN_STRING(REGAIN_PROPAGATE_AND_CLONE));
void wrapped_propagate_and_clone(Propagator*, StateArg, double)
    asm("__wrap_" REGAIN_STRING(REGAIN_PROPAGATE_AND_CLONE));

void real_ekf_propagation(StateArg, const Order&, const Order&, const Eigen::MatrixXd&, const Eigen::MatrixXd&)
    asm("__real_" REGAIN_STRING(REGAIN_EKF_PROPAGATION));
void wrapped_ekf_propagation(StateArg, const Order&, const Order&, const Eigen::MatrixXd&, const Eigen::MatrixXd&)
    asm("__wrap_" REGAIN_STRING(REGAIN_EKF_PROPAGATION));

void wrapped_propagate_and_clone(Propagator* propagator, StateArg state, double timestamp) {
  if (position_noise_rate == 0) {
    real_propagate_and_clone(propagator, std::move(state), timestamp);
    return;
  }

  const double variance = position_noise_rate * (timestamp - state->_timestamp);
  if (!std::isfinite(variance))
    throw std::overflow_error("nonfinite position process noise increment");
  PositionNoiseScope noise(state.get(), variance);
  real_propagate_and_clone(propagator, std::move(state), timestamp);
}

void wrapped_ekf_propagation(StateArg state, const Order& order_new, const Order& order_old,
                             const Eigen::MatrixXd& Phi, const Eigen::MatrixXd& Q) {
  if (pending_noise.state != state.get() || pending_noise.variance <= 0 ||
      order_new.empty() || order_new.front() != state->_imu) {
    real_ekf_propagation(std::move(state), order_new, order_old, Phi, Q);
    return;
  }

  // The first block of Q is the IMU error state. Position is expressed
  // in the map frame, and cloning happens after this covariance update.
  const int position = state->_imu->p()->id() - state->_imu->id();
  Eigen::MatrixXd with_position_noise = Q;
  with_position_noise(position, position) += pending_noise.variance;
  with_position_noise(position + 1, position + 1) += pending_noise.variance;
  pending_noise.variance = 0;
  real_ekf_propagation(std::move(state), order_new, order_old, Phi, with_position_noise);
}
