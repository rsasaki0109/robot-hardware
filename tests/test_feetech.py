# SPDX-License-Identifier: Apache-2.0
import math

import pytest

from rhw.drivers import feetech as ft


def test_ping_packet_matches_protocol_example():
    # Dynamixel 1.0 / SCS reference example: ping ID 1
    assert ft.packet(1, ft.PING) == bytes.fromhex("FFFF010201FB")


def test_parse_status_roundtrip():
    body = bytes([3, 4, 0, 0x00, 0x08])
    data = b"\xff\xff" + body + bytes([ft.checksum(body)])
    assert ft.parse_status(data) == (3, 0, b"\x00\x08")
    with pytest.raises(ValueError):
        ft.parse_status(data[:-1] + b"\x00")


def test_sync_write_layout():
    pkt = ft.sync_write(ft.ADDR_GOAL_POSITION, 2, {2: ft.u16(2048), 1: ft.u16(1)})
    assert pkt[:5] == bytes([0xFF, 0xFF, 0xFE, 2 + 2 + 2 * 3, ft.SYNC_WRITE])
    assert pkt[5:7] == bytes([ft.ADDR_GOAL_POSITION, 2])
    assert pkt[7:10] == bytes([1, 1, 0]) and pkt[10:13] == bytes([2, 0x00, 0x08])


def test_joint_map_roundtrip():
    j = ft.JointMap(5, sign=-1, offset=0.3)
    for q in (-1.0, 0.0, 0.3, 1.2):
        assert abs(j.from_ticks(j.to_ticks(q)) - q) < 2 * math.pi / 4096
    assert j.to_ticks(0.3) == ft.CENTER_TICK


class FakePort:
    def __init__(self):
        self.sent, self.reply = [], b""

    def write(self, data):
        self.sent.append(bytes(data))
        return len(data)

    def read(self, n):
        return self.reply

    def reset_input_buffer(self):
        pass


def test_bus_safety_clamps():
    port = FakePort()
    bus = ft.FeetechBus(port, {"a": ft.JointMap(1)}, {"a": (-0.5, 0.5)}, max_step=0.1)
    body = bytes([1, 4, 0]) + ft.u16(ft.CENTER_TICK)
    port.reply = b"\xff\xff" + body + bytes([ft.checksum(body)])
    with pytest.raises(RuntimeError):
        bus.write_positions({"a": 0.0})
    assert bus.read_positions()["a"] == pytest.approx(0.0)
    assert bus.write_positions({"a": 3.0})["a"] == pytest.approx(0.1)  # rate limited
    for _ in range(10):
        bus.write_positions({"a": 3.0})
    assert bus.write_positions({"a": 3.0})["a"] == pytest.approx(0.5)  # joint limit
