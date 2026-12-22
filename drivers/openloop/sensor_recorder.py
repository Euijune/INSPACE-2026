#!/usr/bin/env python3
"""Sensor-recorder hook of a recording flight: camera frames as C270-like JPEGs and the IMU.

Started by ``sim/launch/launch_route.py`` as ``sensor_recorder.py RUN_DIR SCORE_DIR`` (ROS 2 Python,
``source sim/launch/env.sh``) and stopped with SIGINT. Writes ``RUN_DIR/sensors/``:

- ``frames/<timestamp_sample_us>.jpg``: every camera image (Gazebo transport, 1280x720), encoded with the
  quantization tables and 4:2:2 chroma of a real C270 in MJPEG mode (``configs/regain/c270_camera.json``);
- ``camera.csv``: timestamp_sample_us, receipt_sim_us, host_monotonic_ns, host_realtime_ns, path, bytes,
  source_encoding;
- ``imu.csv``: timestamp_sample_us, receipt_sim_us, host_monotonic_ns, host_realtime_ns, gx, gy, gz, ax, ay, az,
  frame_id;
- ``camera_info.json`` (first CameraInfo) and ``recorder.json`` (counts, errors, clean shutdown).

Both CSV files are line-buffered so that the live estimator of the recording can read them while they grow.
Ground truth is written by ``sim/launch/record_truth.py`` into SCORE_DIR, never here.
"""
import csv
import io
import json
from pathlib import Path
from queue import Full, Queue
import sys
from threading import Thread
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLOCK = ('receipt_sim_us', 'host_monotonic_ns', 'host_realtime_ns')
SAMPLE = ('timestamp_sample_us',) + CLOCK


def encode_jpeg(data, width, height, step, encoding, tables, subsampling, expected):
    from PIL import Image
    if (width, height) != expected or encoding not in ('rgb8', 'bgr8'):
        raise ValueError('Unexpected camera image: {}x{} {}'.format(width, height, encoding))
    rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, step)[:, :width * 3].reshape(height, width, 3)
    if encoding == 'bgr8':
        rgb = rgb[:, :, ::-1]
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, format='JPEG', qtables=tables, subsampling=subsampling, optimize=False)
    return output.getvalue()


def stamp(msg):
    return msg.header.stamp.sec * 1000000 + msg.header.stamp.nanosec // 1000


def record(run_dir):
    import rclpy
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.transport13 import Node as GzNode
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Imu

    camera = json.loads((ROOT / 'configs/regain/c270_camera.json').read_text())
    tables = [camera['jpeg']['luma_table'], camera['jpeg']['chroma_table']]
    subsampling = camera['jpeg']['subsampling']
    expected = (camera['width'], camera['height'])
    out = run_dir / 'sensors'
    (out / 'frames').mkdir(parents=True)
    queue = Queue(maxsize=128)
    errors = []
    counts = dict(frames_received=0, frames_written=0, frames_overflow=0, imu=0)
    rclpy.init(args=[])
    node = Node('regain_sensor_recorder', parameter_overrides=[Parameter('use_sim_time', value=True)])
    qos = QoSProfile(depth=512, reliability=ReliabilityPolicy.BEST_EFFORT)
    camera_stream = (out / 'camera.csv').open('x', buffering=1, newline='')
    imu_stream = (out / 'imu.csv').open('x', buffering=1, newline='')
    frames = csv.writer(camera_stream)
    frames.writerow(SAMPLE + ('path', 'bytes', 'source_encoding'))
    imu = csv.writer(imu_stream)
    imu.writerow(SAMPLE + ('gx', 'gy', 'gz', 'ax', 'ay', 'az', 'frame_id'))

    def clocks():
        return node.get_clock().now().nanoseconds // 1000, time.monotonic_ns(), time.time_ns()

    def on_imu(m):
        w, a = m.angular_velocity, m.linear_acceleration
        imu.writerow((stamp(m),) + clocks() + (w.x, w.y, w.z, a.x, a.y, a.z, m.header.frame_id))
        counts['imu'] += 1

    def on_info(msg):
        path = out / 'camera_info.json'
        if not path.exists():
            path.write_text(json.dumps(dict(width=msg.width, height=msg.height, k=list(msg.k), p=list(msg.p),
                                            d=list(msg.d), r=list(msg.r), distortion_model=msg.distortion_model,
                                            frame_id=msg.header.frame_id, timestamp_sample_us=stamp(msg)),
                                       indent=2) + '\n')

    pixel_formats = GzImage.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_name
    encodings = {pixel_formats[key].number: value for key, value in (('RGB_INT8', 'rgb8'), ('BGR_INT8', 'bgr8'))}

    def on_camera(msg):
        counts['frames_received'] += 1
        sample = msg.header.stamp.sec * 1000000 + msg.header.stamp.nsec // 1000
        try:
            queue.put_nowait((sample, clocks(), msg.data, msg.width, msg.height, msg.step,
                              encodings.get(msg.pixel_format_type, 'unsupported')))
        except Full:
            counts['frames_overflow'] += 1

    def jpeg_writer():
        previous = None
        while True:
            item = queue.get()
            if item is None:
                return
            sample, receipt, data, width, height, step, encoding = item
            try:
                if previous is not None and sample <= previous:
                    raise ValueError('Camera sample out of order: {}, {}'.format(previous, sample))
                previous = sample
                data = encode_jpeg(data, width, height, step, encoding, tables, subsampling, expected)
                name = 'frames/{}.jpg'.format(sample)
                with (out / name).open('xb') as stream:
                    stream.write(data)
                frames.writerow((sample,) + receipt + (name, len(data), encoding))
                counts['frames_written'] += 1
            except Exception as error:   # keep recording; the export rejects a recording with errors
                if not errors:
                    errors.append(str(error))

    camera_node = GzNode()
    camera_node.subscribe(GzImage, '/nav/camera/image', on_camera)
    node.create_subscription(CameraInfo, '/nav/camera/camera_info', on_info, qos)
    node.create_subscription(Imu, '/nav/imu', on_imu, qos)
    writer = Thread(target=jpeg_writer)
    writer.start()
    clean = False
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        clean = True
    finally:
        camera_node.unsubscribe('/nav/camera/image')
        queue.put(None)
        writer.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        camera_stream.close()
        imu_stream.close()
    counts.update(errors=errors, clean_shutdown=clean, codec='MJPEG', camera_transport='gazebo_transport',
                  width=expected[0], height=expected[1], chroma='4:2:2')
    (out / 'recorder.json').write_text(json.dumps(counts, indent=2) + '\n')


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ('-h', '--help') else 2)
    record(Path(sys.argv[1]))
