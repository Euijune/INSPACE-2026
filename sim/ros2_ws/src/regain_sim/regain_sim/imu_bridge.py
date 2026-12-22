"""ros_gz_bridge configuration for the vehicle IMU (the Gazebo topic depends on world and model names)."""
from __future__ import annotations

import re

from .topics import IMU

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_]+$")


def _checked_name(value: str, label: str) -> str:
    result = str(value)
    if not _SAFE_NAME.fullmatch(result):
        raise ValueError(f"{label} must contain only letters, digits, and underscores")
    return result


def gz_imu_topic(world: str, model_name: str) -> str:
    return (f"/world/{_checked_name(world, 'world')}/model/{_checked_name(model_name, 'model_name')}/"
            "link/base_link/sensor/imu_sensor/imu")


def imu_bridge_config(world: str, model_name: str) -> str:
    return (
        f'- ros_topic_name: "{IMU}"\n'
        f'  gz_topic_name: "{gz_imu_topic(world, model_name)}"\n'
        '  ros_type_name: "sensor_msgs/msg/Imu"\n'
        '  gz_type_name: "gz.msgs.IMU"\n'
        "  subscriber_queue: 1\n"
        "  publisher_queue: 1\n"
        "  lazy: false\n"
        "  direction: GZ_TO_ROS\n"
        "  qos_profile: SENSOR_DATA\n"
        '  frame_id: "base_link"\n'
    )
