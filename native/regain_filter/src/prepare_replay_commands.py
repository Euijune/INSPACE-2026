"""Add research replay commands to a generated Proposed native filter."""

import argparse
from pathlib import Path

COMMANDS = r'''
  // Research-only covariance operations and inspection at replay epochs.
  if (cmd == "Q" || cmd == "QB") {
    double value = 0.0;
    std::string extra;
    const bool full = cmd == "Q";
    bool valid = bool(z >> value) && !(z >> extra) && std::isfinite(value)
                 && value >= (full ? 1.0 : 0.0);
    if (valid && value != (full ? 1.0 : 0.0)) {
      using Helper = ov_msckf::StateHelper;
      Eigen::MatrixXd covariance = Helper::get_full_covariance(s);
      if (full) {
        covariance *= value;
        valid = covariance.allFinite();
        if (valid) {
          // StateHelper uses only the index and size of each supplied block.
          // This descriptor covers the full matrix, including its cross terms.
          auto full_block = std::make_shared<ov_type::Vec>(covariance.rows());
          full_block->set_local_id(0);
          Helper::set_initial_covariance(s, covariance, {full_block});
        }
      } else {
        const double remaining = std::numeric_limits<double>::max() - covariance.cwiseAbs().maxCoeff();
        valid = covariance.allFinite() && value <= std::sqrt(remaining);
        if (valid) virtual_update::inflate_common_shift(s, value);
      }
    }
    std::cout << "A " << cmd << " " << int(valid);
    if (valid) std::cout << " " << value;
    std::cout << std::endl;
    continue;
  }
  if (cmd == "J") {
    std::string which, extra;
    double timestamp = s->_timestamp;
    std::shared_ptr<ov_type::PoseJPL> pose;
    if ((z >> which) && !(z >> extra)) {
      if (which == "now") {
        pose = s->_imu->pose();
      } else {
        std::istringstream time_value(which);
        if ((time_value >> timestamp) && time_value.eof() && std::isfinite(timestamp)) {
          const auto clone = s->_clones_IMU.find(timestamp);
          if (clone != s->_clones_IMU.end()) pose = clone->second;
        }
      }
    }
    if (pose) {
      const Eigen::Matrix3d position_covariance =
          ov_msckf::StateHelper::get_marginal_covariance(s, {pose->p()});
      std::cout << "A J 1 " << timestamp << " " << pose->pos().transpose() << " "
                << pose->quat().transpose() << " " << position_covariance(0, 0)
                << " " << position_covariance(0, 1) << " " << position_covariance(1, 1) << std::endl;
    } else {
      std::cout << "A J 0" << std::endl;
    }
    continue;
  }
  if (cmd == "QC") {
    const Eigen::MatrixXd covariance = ov_msckf::StateHelper::get_full_covariance(s);
    std::cout << "A QC 1 " << covariance.rows();
    for (Eigen::Index row = 0; row < covariance.rows(); ++row)
      for (Eigen::Index col = 0; col < covariance.cols(); ++col)
        std::cout << " " << covariance(row, col);
    std::cout << std::endl;
    continue;
  }
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.proposed.read_text()
    dispatch = '  if(cmd=="V"){'
    if source.count(dispatch) != 1 or any(f'"{tag}"' in source for tag in ("Q", "QB", "QC", "J")):
        raise ValueError("Unexpected Proposed native command interface")
    args.output.write_text(source.replace(dispatch, COMMANDS + dispatch))


if __name__ == "__main__":
    main()
