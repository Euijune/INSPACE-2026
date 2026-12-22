#pragma once

#include <cstdint>
#include <fstream>
#include <istream>
#include <string>
#include <vector>
#include "inflation.h"

namespace regain {

constexpr double gate_threshold = 11.34;

class Protocol {
 public:
  // Strip REGAIN options before the inherited positional argument parser.
  void configure(int& argc, char** argv);
  bool dispatch(const std::string& command, std::istream& input,
                const std::shared_ptr<ov_msckf::State>& state, bool fusion_enabled,
                const Eigen::Vector3d& camera_in_imu);
  void after_propagation(const std::shared_ptr<ov_msckf::State>& state);

 private:
  void branch_state(ov_msckf::State& state);
  bool branch_configured_ = false;
  void candidate(std::istream& input, const std::shared_ptr<ov_msckf::State>& state,
                 bool fusion_enabled, const Eigen::Vector3d& camera_in_imu);
  void finish(std::istream& input, const std::shared_ptr<ov_msckf::State>& state);
  void covariance_check(const std::shared_ptr<ov_msckf::State>& state);
  void start_timeout(std::istream& input, const std::shared_ptr<ov_msckf::State>& state,
                     bool fusion_enabled);
  Expansion apply_ablation(const std::shared_ptr<ov_msckf::State>& state, const char* event,
                           const std::uint64_t* packet = nullptr);
  void record_event(const ov_msckf::State& state, const char* event, const Expansion& result,
                    const std::uint64_t* packet = nullptr);

  Inflation mode_ = Inflation::Off;
  double horizontal_cap_m_ = 0;
  bool open_ = false;
  bool closed_any_ = false;
  std::uint64_t packet_ = 0;
  std::uint64_t last_closed_ = 0;
  double clone_time_ = 0;
  unsigned tested_ = 0;
  unsigned rejected_ = 0;
  unsigned cancellations_ = 0;
  bool accepted_ = false;
  bool timeout_initialized_ = false;
  bool timeout_armed_ = false;
  double timeout_reference_s_ = 0;
  std::ofstream covariance_dump_;
  std::ofstream expansion_events_;
  std::ofstream expansion_dump_;
  std::ofstream ladder_dump_;
  struct Candidate {
    Eigen::Matrix<double, 3, 6> H;
    Eigen::Vector3d residual;
    Eigen::Matrix3d R;
    double nis;
  };
  std::vector<Candidate, Eigen::aligned_allocator<Candidate>> rejected_candidates_;
  void dump_ladder(const ov_msckf::State& state, std::uint64_t packet,
                   const Eigen::MatrixXd& prior, const Eigen::MatrixXd& posterior);
};

// Active only around the inherited VIO update calls.
class VioScope {
 public:
  explicit VioScope(const char* kind);
  ~VioScope();

 private:
  const char* previous_;
};

}  // namespace regain
