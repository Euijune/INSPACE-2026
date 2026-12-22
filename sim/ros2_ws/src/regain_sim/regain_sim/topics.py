"""ROS 2 topic contract between the simulator side and a route estimator.

Sensor topics come from the Gazebo bridge (``config/bridge_base.yaml`` and the
IMU bridge written per run). Mission topics are published by the mission
supervisor. A route estimator publishes its PX4 external-vision odometry and a
health message; the supervisor hands ROUTE to the estimator only after the
health message reports a geographically initialized, accepted estimate.
"""

# Gazebo bridge (simulation time stamps).
CLOCK = '/clock'
CAMERA_IMAGE = '/nav/camera/image'
CAMERA_INFO = '/nav/camera/camera_info'
IMU = '/nav/imu'
# Simulator ground truth in map ENU. For scoring and the GNSS sensor model only;
# never an estimator input.
GROUND_TRUTH = '/nav/ground_truth'

# Mission supervisor -> everyone (std_msgs/String with one JSON object).
MISSION_EVENTS = '/regain/mission/events'
MISSION_PROGRESS = '/regain/mission/native_progress'
# One-shot EKF2 hold-start seed (std_msgs/String JSON, latched).
KNOWN_START = '/regain/mission/known_start'
KNOWN_START_POLICY = 'target_altitude_known_start'

# Route estimator -> mission supervisor (std_msgs/String JSON).
ESTIMATOR_HEALTH = '/regain/estimator/health'
# Route estimator -> PX4 EKF2 (px4_msgs/VehicleOdometry).
PX4_VISUAL_ODOMETRY = '/fmu/in/vehicle_visual_odometry'


def mission_event_qos():
    """Reliable, transient-local and deep enough for a phase change followed by a burst of events."""
    from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
    return QoSProfile(depth=256, reliability=QoSReliabilityPolicy.RELIABLE,
                      durability=QoSDurabilityPolicy.TRANSIENT_LOCAL, history=QoSHistoryPolicy.KEEP_LAST)


def known_start_qos():
    """Latched single message: late subscribers still receive the seed."""
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                      reliability=ReliabilityPolicy.RELIABLE)
