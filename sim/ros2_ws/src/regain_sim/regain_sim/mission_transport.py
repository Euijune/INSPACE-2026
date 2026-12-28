"""Nonblocking MAVLink transport: heartbeat, mission upload, commands and parameters."""

import math
import struct
from typing import Any, Sequence

from pymavlink import mavutil

from .geodesy import GeodeticOrigin
from .native_mission import MissionItem


_PARAM_ID_MAX_LENGTH = 16


def int32_as_param_float(value: 'int') -> 'float':
    """PX4 carries MAV_PARAM_TYPE_INT32 values byte-wise inside the float field."""
    number = int(value)
    if not -2**31 <= number < 2**31:
        raise ValueError("int32 parameter value is out of range")
    return struct.unpack("<f", struct.pack("<i", number))[0]


def param_float_as_int32(value: 'float') -> 'int':
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def _param_id(name: 'object') -> 'str':
    text = name.decode("ascii", "ignore") if isinstance(name, bytes) else str(name)
    return text.strip("\x00")


class NativeMissionTransport:
    """Nonblocking MAVLink mission uploader and command transport."""

    HEARTBEAT_INTERVAL_S = 0.5
    UPLOAD_RETRY_INTERVAL_S = 1.0
    UPLOAD_TIMEOUT_S = 10.0
    # PX4 requests one item per supervisor tick (~50 ms observed); allow 0.1 s
    # per item so long routes do not fail deterministically on the fixed floor.
    UPLOAD_SECONDS_PER_ITEM = 0.1
    MAX_UPLOAD_RETRIES = 3
    SOURCE_SYSTEM = 254
    SOURCE_COMPONENT = 190

    def __init__(self, host: 'str' = "127.0.0.1", port: 'int' = 18570,
                 *, timeout_scale: 'float' = 1.0, connection: 'Any' = None) -> 'None':
        """``connection``: an open pymavlink connection shared with other users of the same link (the board's one
        MAVLink port). Its incoming messages are then handed in with ``feed`` instead of being read here."""
        # Slow SITL advances PX4 protocol work in simulation time. Expand only
        # its bounded upload waits; GCS heartbeats retain their real-wall cadence.
        if (isinstance(timeout_scale, bool) or not isinstance(timeout_scale, (int, float))
                or not math.isfinite(timeout_scale) or timeout_scale < 1.0):
            raise ValueError("timeout_scale must be finite and at least one")
        self.timeout_scale = float(timeout_scale)
        if not 1 <= int(port) <= 65535:
            raise ValueError("port must be between 1 and 65535")
        self._fed = None
        if connection is not None:
            import collections
            self._connection = connection
            self._fed = collections.deque()
        else:
            self._connection = mavutil.mavlink_connection(
                f"udpout:{host}:{int(port)}",
                source_system=self.SOURCE_SYSTEM,
                source_component=self.SOURCE_COMPONENT,
            )
        self.target_system: 'int | None' = None
        self.target_component: 'int | None' = None
        self.upload_complete = False
        self.failure: 'str | None' = None
        self._last_heartbeat_s: 'float | None' = None
        self._items: 'tuple[MissionItem, ...]' = ()
        self._mission_type = int(mavutil.mavlink.MAV_MISSION_TYPE_MISSION)
        self._requested_sequences: 'set[int]' = set()
        self._accepted_ack_seen = False
        self._upload_started_s: 'float | None' = None
        self._last_upload_activity_s: 'float | None' = None
        self._upload_retries = 0
        self._last_requested_sequence: 'int | None' = None
        self._last_request_was_int = False
        # Latest PARAM_VALUE per parameter id, decoded by declared type.
        self.param_values: 'dict[str, dict[str, object]]' = {}

    def poll(self, now_wall_s: 'float') -> 'list[Any]':
        now = self._finite_time(now_wall_s)
        if (
            self._last_heartbeat_s is None
            or now - self._last_heartbeat_s >= self.HEARTBEAT_INTERVAL_S
        ):
            self._send_heartbeat()
            self._last_heartbeat_s = now

        messages: 'list[Any]' = []
        while True:
            if self._fed is not None:
                message = self._fed.popleft() if self._fed else None
            else:
                message = self._connection.recv_match(blocking=False)
            if message is None:
                break
            self._process_message(message, now)
            if self._message_is_visible(message):
                messages.append(message)

        self._service_upload_retry(now)
        return messages

    def feed(self, message: 'Any') -> 'None':
        """Hand in one message read from a shared connection (see ``connection``)."""
        if self._fed is not None:
            self._fed.append(message)

    def start_upload(
        self, items: 'Sequence[MissionItem]', now_wall_s: 'float', mission_type: 'int' = 0
    ) -> 'None':
        """Upload ``items`` with the MAVLink mission protocol; ``mission_type`` 0 is the mission, 1
        (MAV_MISSION_TYPE_FENCE) the geofence. One upload at a time; ``upload_complete`` refers to the newest."""
        now = self._finite_time(now_wall_s)
        self._require_target()
        mission_items = tuple(items)
        if not mission_items:
            raise ValueError("mission upload requires at least one item")
        if not all(isinstance(item, MissionItem) for item in mission_items):
            raise TypeError("mission upload items must be MissionItem values")

        self._items = mission_items
        self._mission_type = int(mission_type)
        self._requested_sequences.clear()
        self._accepted_ack_seen = False
        self.upload_complete = False
        self.failure = None
        self._upload_started_s = now
        self._last_upload_activity_s = now
        self._upload_retries = 0
        self._last_requested_sequence = None
        self._last_request_was_int = False
        self._send_mission_count()

    def command(
        self,
        command: 'int',
        params: 'Sequence[float]',
        now_wall_s: 'float',
    ) -> 'None':
        self._finite_time(now_wall_s)
        target_system, target_component = self._require_target()
        values = tuple(float(value) for value in params)
        if len(values) != 7:
            raise ValueError("command params must contain seven floats")
        self._connection.mav.command_long_send(
            target_system,
            target_component,
            int(command),
            0,
            *values,
        )

    def set_global_origin(self, latitude_deg: 'float', longitude_deg: 'float', altitude_m: 'float') -> 'None':
        target_system, _ = self._require_target()
        origin = GeodeticOrigin(
            float(latitude_deg), float(longitude_deg), float(altitude_m)
        )
        self._connection.mav.set_gps_global_origin_send(
            target_system,
            int(round(origin.latitude_deg * 1.0e7)),
            int(round(origin.longitude_deg * 1.0e7)),
            int(round(origin.altitude_m * 1.0e3)),
        )

    def set_current(self, seq: 'int') -> 'None':
        target_system, target_component = self._require_target()
        sequence = int(seq)
        if sequence < 0:
            raise ValueError("mission sequence must be non-negative")
        self._connection.mav.mission_set_current_send(
            target_system, target_component, sequence
        )

    def request_param_read(self, name: 'str') -> 'None':
        """Request a read-only PARAM_VALUE reply from the discovered vehicle."""
        target_system, target_component = self._require_target()
        param_id = str(name)
        if not param_id or len(param_id) > _PARAM_ID_MAX_LENGTH or not all(ord(c) < 128 for c in param_id):
            raise ValueError("parameter id must be 1-16 ASCII characters")
        self._connection.mav.param_request_read_send(
            target_system, target_component, param_id.encode("ascii"), -1)

    def set_param_int32(self, name: 'str', value: 'int') -> 'None':
        """Request one PX4 integer parameter change; PX4 answers with PARAM_VALUE."""
        target_system, target_component = self._require_target()
        param_id = str(name)
        if not param_id or len(param_id) > _PARAM_ID_MAX_LENGTH or not all(ord(c) < 128 for c in param_id):
            raise ValueError("parameter id must be 1-16 ASCII characters")
        self._connection.mav.param_set_send(
            target_system,
            target_component,
            param_id.encode("ascii"),
            int32_as_param_float(value),
            mavutil.mavlink.MAV_PARAM_TYPE_INT32,
        )

    def set_param_float(self, name: 'str', value: 'float') -> 'None':
        """Request one PX4 float (REAL32) parameter change; PX4 answers with PARAM_VALUE."""
        target_system, target_component = self._require_target()
        param_id = str(name)
        if not param_id or len(param_id) > _PARAM_ID_MAX_LENGTH or not all(ord(c) < 128 for c in param_id):
            raise ValueError("parameter id must be 1-16 ASCII characters")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("float parameter value must be finite")
        self._connection.mav.param_set_send(
            target_system,
            target_component,
            param_id.encode("ascii"),
            number,
            mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
        )

    def param_float(self, name: 'str') -> 'float | None':
        """Latest confirmed REAL32 value of a parameter, or None if not reported."""
        entry = self.param_values.get(str(name))
        if entry is None or entry.get("type") != int(mavutil.mavlink.MAV_PARAM_TYPE_REAL32):
            return None
        return float(entry["value"])

    def param_int32(self, name: 'str') -> 'int | None':
        """Latest confirmed int32 value of a parameter, or None if not reported."""
        entry = self.param_values.get(str(name))
        if entry is None or entry.get("type") != int(mavutil.mavlink.MAV_PARAM_TYPE_INT32):
            return None
        return int(entry["value"])

    @staticmethod
    def _finite_time(value: 'float') -> 'float':
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("now_wall_s must be finite")
        return result

    def upload_timeout_s(self) -> 'float':
        return self.timeout_scale * max(
            float(self.UPLOAD_TIMEOUT_S),
            float(self.UPLOAD_SECONDS_PER_ITEM) * len(self._items),
        )

    def upload_retry_interval_s(self) -> 'float':
        return self.timeout_scale * float(self.UPLOAD_RETRY_INTERVAL_S)

    @staticmethod
    def _is_vehicle_heartbeat(message: 'Any') -> 'bool':
        """Adopt only an autopilot heartbeat; GCS peers can share a forwarded link."""
        try:
            vehicle_type = int(getattr(message, "type", mavutil.mavlink.MAV_TYPE_GENERIC))
            autopilot = int(
                getattr(message, "autopilot", mavutil.mavlink.MAV_AUTOPILOT_GENERIC)
            )
        except (TypeError, ValueError):
            return False
        return (
            vehicle_type != mavutil.mavlink.MAV_TYPE_GCS
            and autopilot != mavutil.mavlink.MAV_AUTOPILOT_INVALID
        )

    def _require_target(self) -> 'tuple[int, int]':
        if self.target_system is None or self.target_component is None:
            raise RuntimeError("vehicle heartbeat has not been received")
        return self.target_system, self.target_component

    def _send_heartbeat(self) -> 'None':
        self._connection.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_GCS,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )

    def _send_mission_count(self) -> 'None':
        target_system, target_component = self._require_target()
        self._connection.mav.mission_count_send(
            target_system, target_component, len(self._items), self._mission_type
        )

    def _process_message(self, message: 'Any', now: 'float') -> 'None':
        message_type = message.get_type()
        if message_type == "HEARTBEAT" and self.target_system is None:
            if not self._is_vehicle_heartbeat(message):
                return
            self.target_system = int(message.get_srcSystem())
            self.target_component = int(message.get_srcComponent())
            return
        if message_type == "PARAM_VALUE" and self._message_is_from_target(message):
            self._record_param_value(message, now)
            return
        if not self._upload_active() or message_type not in {
            "MISSION_REQUEST_INT",
            "MISSION_REQUEST",
            "MISSION_ACK",
        }:
            return
        if not self._message_matches_upload(message):
            return

        self._last_upload_activity_s = now
        if message_type == "MISSION_ACK":
            result = int(message.type)
            if result != mavutil.mavlink.MAV_MISSION_ACCEPTED:
                self.failure = (
                    f"mission upload rejected with MAV_MISSION_RESULT {result}"
                )
                return
            self._accepted_ack_seen = True
            self._finish_if_complete()
            return

        sequence = int(message.seq)
        if not 0 <= sequence < len(self._items):
            self.failure = f"vehicle requested invalid mission sequence {sequence}"
            return
        self._requested_sequences.add(sequence)
        self._last_requested_sequence = sequence
        self._last_request_was_int = message_type == "MISSION_REQUEST_INT"
        self._upload_retries = 0
        if message_type == "MISSION_REQUEST_INT":
            self._send_item_int(sequence, self._items[sequence])
        else:
            self._send_item_legacy(sequence, self._items[sequence])
        self._finish_if_complete()

    def _record_param_value(self, message: 'Any', now: 'float') -> 'None':
        try:
            param_type = int(message.param_type)
            raw = float(message.param_value)
        except (AttributeError, TypeError, ValueError):
            return
        if param_type == int(mavutil.mavlink.MAV_PARAM_TYPE_INT32):
            value: 'object' = param_float_as_int32(raw)
        else:
            value = raw
        self.param_values[_param_id(message.param_id)] = {
            "value": value,
            "type": param_type,
            "received_wall_s": now,
        }

    def _message_matches_upload(self, message: 'Any') -> 'bool':
        return self._message_is_from_target(message) and self._mission_message_is_for_us(
            message
        )

    def _message_is_visible(self, message: 'Any') -> 'bool':
        if not self._message_is_from_target(message):
            return False
        message_type = message.get_type()
        if message_type in {
            "MISSION_REQUEST_INT",
            "MISSION_REQUEST",
            "MISSION_ACK",
        }:
            return self._mission_message_is_for_us(message)
        if message_type == "COMMAND_ACK" and hasattr(message, "target_system"):
            if int(message.target_system) not in {0, self.SOURCE_SYSTEM}:
                return False
            if int(getattr(message, "target_component", 0)) not in {
                0,
                self.SOURCE_COMPONENT,
            }:
                return False
        return True

    def _message_is_from_target(self, message: 'Any') -> 'bool':
        if self.target_system is None or self.target_component is None:
            return False
        try:
            return (
                int(message.get_srcSystem()) == self.target_system
                and int(message.get_srcComponent()) == self.target_component
            )
        except (AttributeError, TypeError, ValueError):
            return False

    def _mission_message_is_for_us(self, message: 'Any') -> 'bool':
        return (
            int(getattr(message, "mission_type", 0))
            == self._mission_type
            and int(getattr(message, "target_system", -1)) == self.SOURCE_SYSTEM
            and int(getattr(message, "target_component", -1))
            == self.SOURCE_COMPONENT
        )

    def _send_item_int(self, sequence: 'int', item: 'MissionItem') -> 'None':
        target_system, target_component = self._require_target()
        frame = item.frame
        x = int(round(item.x))
        y = int(round(item.y))
        if frame == mavutil.mavlink.MAV_FRAME_GLOBAL:
            frame = mavutil.mavlink.MAV_FRAME_GLOBAL_INT
            x = int(round(item.x * 1.0e7))
            y = int(round(item.y * 1.0e7))
        self._connection.mav.mission_item_int_send(
            target_system,
            target_component,
            sequence,
            frame,
            item.command,
            0,
            1,
            item.param1,
            item.param2,
            item.param3,
            item.param4,
            x,
            y,
            item.z,
            self._mission_type,
        )

    def _send_item_legacy(self, sequence: 'int', item: 'MissionItem') -> 'None':
        target_system, target_component = self._require_target()
        self._connection.mav.mission_item_send(
            target_system,
            target_component,
            sequence,
            item.frame,
            item.command,
            0,
            1,
            item.param1,
            item.param2,
            item.param3,
            item.param4,
            item.x,
            item.y,
            item.z,
            self._mission_type,
        )

    def _finish_if_complete(self) -> 'None':
        if self._accepted_ack_seen and len(self._requested_sequences) == len(
            self._items
        ):
            self.upload_complete = True

    def _upload_active(self) -> 'bool':
        return bool(
            self._items
            and not self.upload_complete
            and self.failure is None
            and self._upload_started_s is not None
        )

    def _service_upload_retry(self, now: 'float') -> 'None':
        if not self._upload_active():
            return
        assert self._upload_started_s is not None
        assert self._last_upload_activity_s is not None
        if now - self._upload_started_s >= self.upload_timeout_s():
            self.failure = "mission upload timed out"
            return
        if now - self._last_upload_activity_s < self.upload_retry_interval_s():
            return
        if self._upload_retries >= self.MAX_UPLOAD_RETRIES:
            self.failure = "mission upload timed out"
            return
        if self._last_requested_sequence is None:
            self._send_mission_count()
        elif self._last_request_was_int:
            self._send_item_int(
                self._last_requested_sequence,
                self._items[self._last_requested_sequence],
            )
        else:
            self._send_item_legacy(
                self._last_requested_sequence,
                self._items[self._last_requested_sequence],
            )
        self._upload_retries += 1
        self._last_upload_activity_s = now
