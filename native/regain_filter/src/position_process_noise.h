#pragma once

namespace regain {

// Called at native startup after validating the process-noise option.
void set_position_process_noise(double q_m2_per_s);

}  // namespace regain
