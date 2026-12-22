#include "protocol.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include "position_process_noise.h"
#include "ladder_dump.h"
#include "position_yaw.h"
#include "state/StateHelper.h"

namespace {

using ov_msckf::State;
using ov_msckf::StateHelper;
using Order = std::vector<std::shared_ptr<ov_type::Type>>;
using regain::Inflation;

const std::array<std::pair<const char*, Inflation>, 5> modes{{
    {"none", Inflation::None}, {"fut", Inflation::Fut}, {"independent", Inflation::Independent},
    {"shared", Inflation::Shared}, {"fut-capped", Inflation::FutCapped}}};
const std::array<std::pair<const char*, Inflation>, 3> ablations{{
    {"shared-no-landmarks", Inflation::SharedNoLandmarks},
    {"shared-vertical", Inflation::SharedVertical}, {"shared-timeout", Inflation::SharedTimeout}}};
const std::array<std::pair<const char*, Inflation>, 5> ladder_modes{{
    {"full", Inflation::Full}, {"without-m5", Inflation::WithoutM5},
    {"without-m5-m2", Inflation::WithoutM5M2}, {"m1-m4", Inflation::M1M4},
    {"without-m1", Inflation::WithoutM1}}};
constexpr double timeout_s = 10.;

std::ofstream vio_dump;
const char* vio_kind = nullptr;

Inflation parse_mode(const std::string& name) {
  for (const auto& mode : modes)
    if (name == mode.first)
      return mode.second;
  for (const auto& mode : ablations)
    if (name == mode.first)
      return mode.second;
  for (const auto& mode : ladder_modes)
    if (name == mode.first)
      return mode.second;
  throw std::invalid_argument("unrecognized inflation method");
}

double parse_cap(const std::string& text) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value * value) || !(value * value > 0) || value <= 0)
    throw std::invalid_argument("invalid standard deviation cap");
  return value;
}

double parse_position_noise(const std::string& text) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value) || value < 0)
    throw std::invalid_argument("position process noise requires a finite nonnegative rate");
  return value;
}

bool read_packet(std::istream& input, std::uint64_t& packet) {
  std::string token;
  if (!(input >> token) || token.find_first_not_of("0123456789") != std::string::npos)
    return false;
  try {
    packet = std::stoull(token);
    return true;
  } catch (const std::out_of_range&) {
    return false;
  }
}

bool at_end(std::istream& input) {
  std::string extra;
  return !(input >> extra);
}

template <typename Derived>
void print_flat(std::ostream& out, const Eigen::MatrixBase<Derived>& value) {
  for (Eigen::Index row = 0; row < value.rows(); ++row)
    for (Eigen::Index col = 0; col < value.cols(); ++col)
      out << ' ' << value(row, col);
}

void open_dump(std::ofstream& stream, const std::string& path) {
  if (stream.is_open())
    throw std::invalid_argument("duplicate dump option");
  stream.open(path);
  if (!stream)
    throw std::runtime_error("cannot open dump " + path);
  stream << std::setprecision(17);
  stream.exceptions(std::ios::badbit | std::ios::failbit);
}

void dump_vio(const std::shared_ptr<State>& state, const Order& order, const Eigen::MatrixXd& H) {
  if (!vio_kind || !vio_dump.is_open())
    return;
  const auto full = regain::gauge_basis(*state, state->max_covariance_size());
  regain::GaugeBasis basis(H.cols(), 3);
  Eigen::Index offset = 0;
  for (const auto& variable : order) {
    basis.middleRows(offset, variable->size()) = full.middleRows(variable->id(), variable->size());
    offset += variable->size();
  }
  vio_dump << vio_kind << ' ' << state->_timestamp << ' ' << H.rows() << ' ' << H.cols();
  print_flat(vio_dump, H);
  print_flat(vio_dump, basis);
  vio_dump << '\n';
}
}  // namespace

#ifdef REGAIN_EKF_UPDATE
// Reuse the OpenVINS objects. The linker intercepts the call, then forwards
// the original state and matrices without changing the update.
#define REGAIN_STRING_IMPL(x) #x
#define REGAIN_STRING(x) REGAIN_STRING_IMPL(x)
using StateArg = std::shared_ptr<State>;
void real_update(StateArg, const Order&, const Eigen::MatrixXd&, const Eigen::VectorXd&,
                 const Eigen::MatrixXd&) asm("__real_" REGAIN_STRING(REGAIN_EKF_UPDATE));
void wrapped_update(StateArg, const Order&, const Eigen::MatrixXd&, const Eigen::VectorXd&,
                    const Eigen::MatrixXd&) asm("__wrap_" REGAIN_STRING(REGAIN_EKF_UPDATE));
void wrapped_update(StateArg state, const Order& order, const Eigen::MatrixXd& H,
                    const Eigen::VectorXd& residual, const Eigen::MatrixXd& R) {
  dump_vio(state, order, H);
  real_update(std::move(state), order, H, residual, R);
}
#endif

namespace regain {

VioScope::VioScope(const char* kind) : previous_(vio_kind) { vio_kind = kind; }
VioScope::~VioScope() { vio_kind = previous_; }

void Protocol::configure(int& argc, char** argv) {
  int positional_end = 1;
  while (positional_end < argc && std::string(argv[positional_end]).find("--regain-") != 0)
    ++positional_end;
  bool has_position_noise = false;
  double position_noise = 0;
  for (int index = positional_end; index < argc; index += 2) {
    const std::string option = argv[index];
    if (option == "--regain-yaw-cap-rad")
      throw std::invalid_argument("yaw cap is not supported");
    if (index + 1 == argc)
      throw std::invalid_argument("missing value for " + option);
    const std::string value = argv[index + 1];
    if (option == "--regain-inflation" && mode_ == Inflation::Off)
      mode_ = parse_mode(value);
    else if (option == "--regain-horizontal-cap-m" && horizontal_cap_m_ == 0)
      horizontal_cap_m_ = parse_cap(value);
    else if (option == "--regain-position-process-noise") {
      if (has_position_noise)
        throw std::invalid_argument("duplicate position process noise option");
      position_noise = parse_position_noise(value);
      has_position_noise = true;
    } else if (option == "--regain-vio-dump")
      open_dump(vio_dump, value);
    else if (option == "--regain-covariance-checks")
      open_dump(covariance_dump_, value);
    else if (option == "--regain-expansion-events")
      open_dump(expansion_events_, value);
    else if (option == "--regain-ladder-dump")
      open_dump(ladder_dump_, value);
    else if (option == "--regain-expansion-dump")
      open_dump(expansion_dump_, value);
    else
      throw std::invalid_argument("unknown or duplicate option " + option);
  }
  if (has_position_noise && mode_ != Inflation::None)
    throw std::invalid_argument("position process noise requires --regain-inflation none");
  if (mode_ != Inflation::Off && horizontal_cap_m_ == 0)
    throw std::invalid_argument("REGAIN mode requires a horizontal standard deviation cap");
  if (expansion_events_.is_open())
    expansion_events_ << "event\tfilter_time_s\treference_time_s\tpacket\tcapture_time_s\tapplied\tq_m2\t"
                         "horizontal_trace_added_m2\thorizontal_cap_reached\n";
  set_position_process_noise(position_noise);
  argc = positional_end;
}

bool Protocol::dispatch(const std::string& command, std::istream& input,
                        const std::shared_ptr<State>& state, bool fusion_enabled,
                        const Eigen::Vector3d& camera_in_imu) {
  if (command == "YC" && covariance_dump_.is_open()) {
    covariance_check(state);
    std::cout << "A YC 1" << std::endl;
    return true;
  }
  if (mode_ == Inflation::Off)
    return false;
  if (command == "YS")
    branch_state(*state);
  else if (command == "YM") {
    std::string method;
    if (!fusion_enabled || open_ || branch_configured_ || !(input >> method) || !at_end(input))
      throw std::runtime_error("Invalid method change");
    mode_ = parse_mode(method);
    branch_configured_ = true;
    std::cout << "A YM " << method << std::endl;
  } else if (command == "YB")
    candidate(input, state, fusion_enabled, camera_in_imu);
  else if (command == "YE")
    finish(input, state);
  else if (command == "YI" && mode_ == Inflation::SharedTimeout)
    start_timeout(input, state, fusion_enabled);
  else if (command == "V" || command == "D" || command == "Q" || command == "QB")
    throw std::runtime_error("archived map-update or inflation command in direct mode");
  else if (open_ && command != "J" && command != "QC")
    throw std::runtime_error("native input interleaved with an open response");
  else
    return false;
  return true;
}

void Protocol::branch_state(State& state) {
  if (open_)
    throw std::runtime_error("Open observation transaction at branch");
  auto write_type = [](const std::shared_ptr<ov_type::Type>& type) {
    std::cout << ' ' << type->id() << ' ' << type->value().size();
    print_flat(std::cout, type->value());
    print_flat(std::cout, type->fej());
  };
  using Key = std::size_t;
  auto write_map = [&write_type](const auto& values) {
    std::vector<Key> keys;
    for (const auto& value : values)
      keys.push_back(value.first);
    std::sort(keys.begin(), keys.end());
    std::cout << ' ' << keys.size();
    for (const auto key : keys) {
      std::cout << ' ' << key;
      write_type(values.at(key));
    }
  };
  std::cout << "A YS " << state._timestamp << ' ' << closed_any_ << ' ' << last_closed_;
  write_type(state._imu);
  std::cout << ' ' << state._clones_IMU.size();
  for (const auto& clone : state._clones_IMU) {
    std::cout << ' ' << clone.first;
    write_type(clone.second);
  }
  write_map(state._features_SLAM);
  write_map(state._calib_IMUtoCAM);
  write_map(state._cam_intrinsics);
  write_type(state._calib_dt_CAMtoIMU);
  write_type(state._calib_imu_dw);
  write_type(state._calib_imu_da);
  write_type(state._calib_imu_tg);
  write_type(state._calib_imu_GYROtoIMU);
  write_type(state._calib_imu_ACCtoIMU);
  std::cout << std::endl;
}

void Protocol::start_timeout(std::istream& input, const std::shared_ptr<State>& state,
                             bool fusion_enabled) {
  const bool valid = fusion_enabled && !open_ && !timeout_initialized_ && at_end(input) &&
                     std::isfinite(state->_timestamp);
  if (valid) {
    timeout_reference_s_ = state->_timestamp;
    timeout_initialized_ = true;
    timeout_armed_ = true;
    record_event(*state, "joint_initialization", Expansion{});
  }
  std::cout << "A YI " << int(valid);
  if (valid)
    std::cout << ' ' << timeout_reference_s_;
  std::cout << std::endl;
}

void Protocol::after_propagation(const std::shared_ptr<State>& state) {
  if (mode_ != Inflation::SharedTimeout || !timeout_armed_ ||
      state->_timestamp < timeout_reference_s_ + timeout_s)
    return;
  // Consume the interval even when the current covariance already meets the cap.
  timeout_armed_ = false;
  apply_ablation(state, "timeout");
}

Expansion Protocol::apply_ablation(const std::shared_ptr<State>& state, const char* event,
                                  const std::uint64_t* packet) {
  const Eigen::MatrixXd prior = StateHelper::get_full_covariance(state);
  const Inflation operation = mode_ == Inflation::SharedTimeout ? Inflation::Shared : mode_;
  Expansion result = expand(*state, prior, operation, horizontal_cap_m_);
  if (result.posterior.size() > 0)
    install_covariance(state, result.posterior);
  record_event(*state, event, result, packet);
  if (expansion_dump_.is_open()) {
    auto& dump = expansion_dump_;
    dump << "D " << state->_timestamp << ' ' << event << ' ' << prior.rows() << ' '
         << state->_imu->p()->id() << ' ' << state->_clones_IMU.size();
    for (const auto& clone : state->_clones_IMU)
      dump << ' ' << clone.second->p()->id();
    dump << ' ' << state->_features_SLAM.size();
    for (const auto& landmark : state->_features_SLAM)
      dump << ' ' << landmark.second->id();
    dump << '\n';
    print_flat(dump, prior);
    dump << '\n';
    // Read back from OpenVINS so the dump also checks covariance installation.
    print_flat(dump, StateHelper::get_full_covariance(state));
    dump << '\n';
  }
  return result;
}

void Protocol::record_event(const State& state, const char* event, const Expansion& result,
                            const std::uint64_t* packet) {
  if (!expansion_events_.is_open())
    return;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto& out = expansion_events_;
  out << event << '\t' << state._timestamp << '\t'
      << (timeout_initialized_ ? timeout_reference_s_ : nan) << '\t';
  if (packet)
    out << *packet;
  else
    out << '-';
  out << '\t' << (packet ? clone_time_ : nan) << '\t' << int(result.posterior.size() > 0) << '\t'
      << result.translation_variance << '\t' << result.horizontal_added << '\t'
      << int(result.horizontal_capped) << std::endl;
}

void Protocol::candidate(std::istream& input, const std::shared_ptr<State>& state,
                         bool fusion_enabled, const Eigen::Vector3d& camera_in_imu) {
  std::uint64_t packet = 0;
  double stamp = 0;
  Eigen::Vector3d observed = Eigen::Vector3d::Zero();
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(3, 3);
  bool parsed = read_packet(input, packet);
  const bool packet_ok = parsed && (open_ ? packet == packet_ : !closed_any_ || packet > last_closed_);
  parsed = parsed && bool(input >> stamp >> observed.x() >> observed.y() >> observed.z());
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 3; ++col)
      parsed = parsed && bool(input >> R(row, col));
  parsed = parsed && at_end(input);

  const double nan = std::numeric_limits<double>::quiet_NaN();
  Eigen::VectorXd residual = Eigen::Vector3d::Constant(nan);
  Eigen::MatrixXd S = Eigen::Matrix3d::Constant(nan);
  double nis = nan;
  std::string decision = "sequence_error";
  unsigned index = 0;
  double imu_time = 0;
  Eigen::Vector3d imu_before, imu_after;
  std::size_t clone_count = 0;
  double* clone_positions = nullptr;
  if (packet_ok && !accepted_) {
    if (!open_) {
      open_ = true;
      packet_ = packet;
      clone_time_ = stamp;
    }
    index = tested_++;
    decision = "invalid";
    const double scale = R.cwiseAbs().maxCoeff();
    if (parsed && std::isfinite(stamp) && stamp == clone_time_ && fusion_enabled &&
        (mode_ != Inflation::SharedTimeout || timeout_initialized_) &&
        observed.allFinite() && R.allFinite() && scale > 0 &&
        (R - R.transpose()).cwiseAbs().maxCoeff() <= 1e-12 * scale) {
      R = R.selfadjointView<Eigen::Upper>().toDenseMatrix();
      const auto clone = state->_clones_IMU.find(stamp);
      if (clone == state->_clones_IMU.end()) {
        decision = "missing_clone";
      } else if (R.llt().info() == Eigen::Success) {
        const auto& pose = clone->second;
        const auto rotation = state->_options.do_fej ? pose->Rot_fej() : pose->Rot();
        if (rotation.row(0).head<2>().squaredNorm() > 1e-12 &&
            pose->Rot().row(0).head<2>().squaredNorm() > 1e-12) {
          const Order order{pose};
          const Eigen::MatrixXd H = h702::measurement_jacobian(rotation, camera_in_imu);
          residual = h702::residual(observed, h702::observation(pose->pos(), pose->Rot(), camera_in_imu));
          // Match the upper-triangle convention and matrix sizes of StateHelper::EKFUpdate.
          S.triangularView<Eigen::Upper>() = H * StateHelper::get_marginal_covariance(state, order) * H.transpose();
          S.triangularView<Eigen::Upper>() += R;
          S = S.selfadjointView<Eigen::Upper>().toDenseMatrix();
          if (residual.allFinite() && S.allFinite()) {
            const Eigen::LLT<Eigen::MatrixXd, Eigen::Upper> factor(S);
            if (factor.info() == Eigen::Success)
              nis = residual.dot(factor.solve(residual));
            if (std::isfinite(nis) && nis >= 0) {
              accepted_ = nis <= gate_threshold;
              if (accepted_) {
                imu_time = state->_timestamp;
                imu_before = state->_imu->pos();
                clone_count = state->_clones_IMU.size();
                // Seven doubles per clone. Use stack storage so recording does
                // not change the allocator state used by the EKF and VIO.
                clone_positions = static_cast<double*>(__builtin_alloca(7 * clone_count * sizeof(double)));
                double* row = clone_positions;
                for (const auto& entry : state->_clones_IMU) {
                  row[0] = entry.first;
                  Eigen::Map<Eigen::Vector3d>(row + 1) = entry.second->pos();
                  row += 7;
                }
                StateHelper::EKFUpdate(state, order, H, residual, R);
                if (mode_ == Inflation::SharedTimeout) {
                  timeout_reference_s_ = state->_timestamp;
                  timeout_armed_ = true;
                  record_event(*state, "accepted", Expansion{}, &packet);
                }
                imu_after = state->_imu->pos();
                row = clone_positions;
                for (const auto& entry : state->_clones_IMU) {
                  Eigen::Map<Eigen::Vector3d>(row + 4) = entry.second->pos();
                  row += 7;
                }
                decision = "accepted";
              } else {
                if (ladder_dump_.is_open() && branch_configured_)
                  rejected_candidates_.push_back({H, residual, R, nis});
                ++rejected_;
                decision = "rejected";
              }
            }
          }
        }
      }
    }
  }

  std::cout << "A YB " << packet << ' ' << index << ' ' << decision << ' ' << nis;
  print_flat(std::cout, residual);
  print_flat(std::cout, S);
  std::cout << ' ' << gate_threshold << std::endl;
  if (clone_positions) {
    std::cout << "A YC " << packet << ' ' << imu_time << ' ' << clone_count;
    print_flat(std::cout, imu_before);
    print_flat(std::cout, imu_after);
    for (std::size_t i = 0; i < 7 * clone_count; ++i)
      std::cout << ' ' << clone_positions[i];
    std::cout << std::endl;
  }
}

void Protocol::dump_ladder(const State& state, std::uint64_t packet,
                           const Eigen::MatrixXd& prior, const Eigen::MatrixXd& posterior) {
  const auto& clone = state._clones_IMU.at(clone_time_);
  if (rejected_candidates_.size() != rejected_)
    throw std::runtime_error("Unmatched ladder rejected candidates");
  ladder_dump_ << "D " << packet << ' ' << state._timestamp << ' ' << clone_time_ << ' '
               << clone->q()->id() << ' ' << clone->p()->id() << ' ' << rejected_candidates_.size() << '\n';
  dump_ladder_state(ladder_dump_, state, prior);
  for (const auto& candidate : rejected_candidates_) {
    ladder_dump_ << candidate.nis;
    print_flat(ladder_dump_, candidate.H);
    print_flat(ladder_dump_, candidate.residual);
    print_flat(ladder_dump_, candidate.R);
    ladder_dump_ << '\n';
  }
  dump_matrix(ladder_dump_, posterior);
}

void Protocol::finish(std::istream& input, const std::shared_ptr<State>& state) {
  std::uint64_t packet = 0;
  const bool parsed = read_packet(input, packet);
  input >> std::ws;
  bool allow_inflation = true;
  bool valid_option = true;
  if (!input.eof()) {
    std::string option;
    valid_option = bool(input >> option) && option == "0";
    allow_inflation = false;
  }
  const bool valid = parsed && valid_option && at_end(input) &&
                     (open_ ? packet == packet_ : !closed_any_ || packet > last_closed_);
  Expansion result;
  const char* decision = "sequence_error";
  const unsigned tested = valid ? tested_ : 0;
  const unsigned rejected = valid ? rejected_ : 0;
  if (valid) {
    if (accepted_) {
      decision = "accepted";
    } else if (tested == 0) {
      decision = "empty";
    } else if (tested != rejected) {
      decision = "untestable";
    } else {
      decision = "all_rejected";
      if (!allow_inflation) {
        // All methods use the ordinary update during catch-up.
      } else if (mode_ == Inflation::SharedNoLandmarks || mode_ == Inflation::SharedVertical) {
        result = apply_ablation(state, "all_rejected", &packet);
      } else if (mode_ != Inflation::SharedTimeout) {
        const auto prior = StateHelper::get_full_covariance(state);
        result = expand(*state, prior, mode_, horizontal_cap_m_);
        if (result.fut_cancelled)
          ++cancellations_;
        if (result.posterior.size() > 0)
          install_covariance(state, result.posterior);
        if (ladder_dump_.is_open())
          dump_ladder(*state, packet, prior, StateHelper::get_full_covariance(state));
      }
    }
    rejected_candidates_.clear();
    open_ = false;
    closed_any_ = true;
    last_closed_ = packet;
    tested_ = rejected_ = 0;
    accepted_ = false;
  }
  std::cout << "A YE " << packet << ' ' << decision << ' ' << tested << ' ' << rejected << ' '
            << int(result.posterior.size() > 0) << ' ' << result.horizontal_added << ' ' << result.yaw_added
            << ' ' << result.fut_factor << ' ' << int(result.horizontal_capped) << ' '
            /* Reserved yaw_cap_reached field. */ << 0 << ' ' << cancellations_ << std::endl;
}

void Protocol::covariance_check(const std::shared_ptr<State>& state) {
  const auto prior = StateHelper::get_full_covariance(state);
  const auto min_eigenvalue = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(prior, Eigen::EigenvaluesOnly)
                                  .eigenvalues().minCoeff();
  for (const double cap_m : {1000000., 5.}) {
    auto& dump = covariance_dump_;
    dump << state->_timestamp << ' ' << prior.rows() << ' ' << state->_clones_IMU.size() << ' '
         << state->_features_SLAM.size() << ' ' << min_eigenvalue << ' ' << cap_m;
    for (const auto& mode : modes) {
      const auto expanded = expand(*state, prior, mode.second, cap_m);
      dump << ' ' << expanded.horizontal_added << ' ' << expanded.yaw_added << ' '
           << expanded.fut_factor << ' ' << int(expanded.fut_cancelled) << ' '
           << expanded.position_components_limited;
    }
    dump << '\n';
  }
}

}  // namespace regain
