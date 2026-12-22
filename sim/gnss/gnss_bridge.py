#!/usr/bin/env python3
"""Simulated GNSS receiver: ground truth plus the Gauss-Markov bias, sent to PX4 as MAVLink HIL_GPS.

Fixes are sent in the phases allowed by ``phases.GnssPhases`` (all phases in a
recording flight, every phase except ROUTE in a closed-loop flight). Writes to
the scoring folder only:

- ``gnss_bias.jsonl``: one row per bias sample (sent or suppressed), with the
  truth and transmitted positions of sent fixes.
- ``gnss_bridge_events.jsonl``: start/stop, phase changes, PX4's decoded GNSS
  fixes and EKF2 source flags.
"""
import argparse
import json
import math
from pathlib import Path
import time

from gnss_model import BiasClock, GnssErrorModel
from phases import GnssPhases, MODES


def row(stream, **payload):
    stream.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")


def stamp_us(message):
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000 + int(stamp.nanosec) // 1_000


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resolution", required=True, type=Path, help="environment_resolution.json of the run")
    parser.add_argument("--score-dir", required=True, type=Path, help="scoring folder (never read by an estimator)")
    parser.add_argument("--seed", required=True, type=int, help="GNSS error process seed")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--config", required=True, type=Path, help="GNSS model parameters (configs/sim/gnss.json)")
    args, ros_args = parser.parse_known_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    import rclpy
    from nav_msgs.msg import Odometry
    from pymavlink import mavutil
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from px4_msgs.msg import EstimatorStatusFlags, SensorGps
    from regain_sim.geodesy import GeodeticOrigin
    from regain_sim.hil_gps import HIL_GPS_FIELDS, hil_gps_fields
    from regain_sim.topics import GROUND_TRUTH, MISSION_EVENTS, mission_event_qos

    config = json.loads(args.config.read_text())
    link_config = config["mavlink"]
    model = GnssErrorModel.from_config(args.config)
    origin = GeodeticOrigin(*json.loads(args.resolution.read_text())["origin"])
    route_gnss = json.loads(args.config.read_text()).get("closed_loop_route_gnss", "withheld")
    if route_gnss not in ("sent", "withheld"):
        raise ValueError("closed_loop_route_gnss must be 'sent' or 'withheld'")
    gates = GnssPhases(args.mode, route_sends=route_gnss == "sent")
    bias = BiasClock(model, args.seed)

    class Bridge(Node):
        def __init__(self, stream, evidence):
            super().__init__("regain_gnss_bridge")
            self.stream = stream
            self.evidence = evidence
            self.sent = 0
            self.suppressed = 0
            self.link = mavutil.mavlink_connection(f"udpout:{link_config['host']}:{int(link_config['port'])}",
                                                   source_system=int(link_config["system_id"]),
                                                   source_component=int(link_config["component_id"]))
            self.create_subscription(Odometry, GROUND_TRUTH, self.on_truth, qos_profile_sensor_data)
            self.create_subscription(String, MISSION_EVENTS, self.on_phase, mission_event_qos())
            self.create_subscription(SensorGps, "/fmu/out/vehicle_gps_position", self.on_gps, qos_profile_sensor_data)
            self.create_subscription(EstimatorStatusFlags, "/fmu/out/estimator_status_flags", self.on_flags,
                                     qos_profile_sensor_data)
            row(evidence, event="started", mode=args.mode, route_gnss=route_gnss, seed=args.seed, seed_source="argument",
                truth_derived=False, sigma_enu_m=model.sigma_enu_m.tolist(), tau_s=model.tau_s,
                rate_hz=1e6 / model.period_us, eph_m=model.eph_m, epv_m=model.epv_m, transport="mavlink_hil_gps")

        def now_us(self):
            return self.get_clock().now().nanoseconds // 1000

        def on_phase(self, message):
            try:
                event = json.loads(message.data)
            except json.JSONDecodeError:
                return
            if isinstance(event, dict) and event.get("event") == "state" and gates.accept(event.get("state")):
                row(self.evidence, event="phase", phase=gates.phase, sending=gates.sends,
                    phase_sim_us=event["receipt_sim_us"], receipt_sim_us=self.now_us(),
                    sent=self.sent, suppressed=self.suppressed)

        def on_truth(self, message):
            timestamp = stamp_us(message)
            sample = bias.sample(timestamp)
            if sample is None:
                return
            common = dict(timestamp_sample_us=timestamp, receipt_sim_us=self.now_us(), phase=gates.phase,
                          bias_enu_m=sample.tolist(), sent=gates.sends)
            if not gates.sends:
                self.suppressed += 1
                row(self.stream, **common)
                return
            position = message.pose.pose.position
            truth = (position.x, position.y, position.z)
            biased = [a + float(b) for a, b in zip(truth, sample)]
            fix = hil_gps_fields(biased, origin=origin, eph_m=model.eph_m, epv_m=model.epv_m,
                                 fix_type=model.fix_type, satellites=model.satellites_visible, sample_us=timestamp)
            payload = {name: fix[name] for name in HIL_GPS_FIELDS}
            self.link.mav.hil_gps_send(*payload.values())
            self.sent += 1
            row(self.stream, **common, truth_enu_m=truth, transmitted_enu_m=biased, hil_gps=payload)

        def on_gps(self, msg):
            values = (float(msg.latitude_deg), float(msg.longitude_deg), float(msg.altitude_msl_m),
                      float(msg.eph), float(msg.epv))
            if all(math.isfinite(x) for x in values):
                row(self.evidence, event="px4_gps", phase=gates.phase, receipt_sim_us=self.now_us(),
                    host_monotonic_ns=time.monotonic_ns(), timestamp_us=int(msg.timestamp),
                    timestamp_sample_us=int(msg.timestamp_sample), latitude_deg=values[0], longitude_deg=values[1],
                    altitude_msl_m=values[2], eph_m=values[3], epv_m=values[4], fix_type=int(msg.fix_type),
                    device_id=int(msg.device_id))

        def on_flags(self, msg):
            row(self.evidence, event="ekf2_flags", phase=gates.phase, receipt_sim_us=self.now_us(),
                timestamp_us=int(msg.timestamp), gnss_position=bool(msg.cs_gnss_pos),
                gnss_height=bool(msg.cs_gps_hgt), ev_position=bool(msg.cs_ev_pos),
                ev_height=bool(msg.cs_ev_hgt), dead_reckoning=bool(msg.cs_inertial_dead_reckoning))

    args.score_dir.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=ros_args)
    with (args.score_dir / "gnss_bias.jsonl").open("x", buffering=1) as stream, \
            (args.score_dir / "gnss_bridge_events.jsonl").open("x", buffering=1) as evidence:
        node = Bridge(stream, evidence)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            row(evidence, event="stopped", sent=node.sent, suppressed=node.suppressed)
            node.link.close()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
