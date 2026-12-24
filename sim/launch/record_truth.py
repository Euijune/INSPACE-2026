#!/usr/bin/env python3
"""Sensor-recorder hook that writes the scoring references of a flight into the scoring folder.

Usage (started by launch_route.py): ``record_truth.py RUN_DIR SCORE_DIR``.

- ``ground_truth.csv``: simulator pose of base_link in map ENU (timestamp_sample_us, east_m, north_m, up_m,
  qx, qy, qz, qw) at the odometry publisher rate (30 Hz).
- ``gazebo_imu.csv``: the Gazebo IMU (body FLU; timestamp_sample_us, gyro, accel), the sensor PX4 SITL reads, to
  check the IMU a companion computer receives from PX4 (HIGHRES_IMU) against it.

Scoring only: nothing here is ever passed to an estimator.
"""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("score_dir", type=Path)
    args = parser.parse_args()

    import rclpy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from regain_sim.topics import GROUND_TRUTH, IMU

    rclpy.init(args=[])
    node = Node("regain_truth_recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
    with (args.score_dir / "ground_truth.csv").open("x", buffering=1) as gt, \
            (args.score_dir / "gazebo_imu.csv").open("x", buffering=1 << 16) as imu_stream:
        imu = csv.writer(imu_stream)
        imu.writerow(("timestamp_sample_us", "gx", "gy", "gz", "ax", "ay", "az"))
        truth = csv.writer(gt)
        truth.writerow(("timestamp_sample_us", "east_m", "north_m", "up_m", "qx", "qy", "qz", "qw"))

        def pose(msg):
            stamp = msg.header.stamp
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            truth.writerow((stamp.sec * 1000000 + stamp.nanosec // 1000, p.x, p.y, p.z, q.x, q.y, q.z, q.w))

        def inertial(msg):
            stamp = msg.header.stamp
            w, a = msg.angular_velocity, msg.linear_acceleration
            imu.writerow((stamp.sec * 1000000 + stamp.nanosec // 1000, w.x, w.y, w.z, a.x, a.y, a.z))

        node.create_subscription(Odometry, GROUND_TRUTH, pose, qos_profile_sensor_data)
        node.create_subscription(Imu, IMU, inertial, qos_profile_sensor_data)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
