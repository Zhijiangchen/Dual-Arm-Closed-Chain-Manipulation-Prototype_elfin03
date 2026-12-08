# -*- coding: utf-8 -*-
"""HPS-FT060E serial protocol converted from the MATLAB V5 bench reader."""
from __future__ import absolute_import, division, print_function


FRAME_SIZE = 34
FRAME_HEADER = (0xF6, 0x6F, 0x1B)
FRAME_TAIL = (0x6F, 0xF6)

START_COMMAND = bytearray([
    0xF6, 0x6F, 0x03, 0x00, 0x00, 0x02, 0xDE, 0xEC, 0x6F, 0xF6])
STOP_COMMAND = bytearray([
    0xF6, 0x6F, 0x03, 0x00, 0x00, 0x03, 0xFF, 0xFC, 0x6F, 0xF6])
HARDWARE_ZERO_COMMAND = bytearray([
    0xF6, 0x6F, 0x03, 0x00, 0x00, 0x0B, 0xF7, 0x7D, 0x6F, 0xF6])


def crc16_ccitt(data):
    """MATLAB crc16ccitt: initial FFFF, polynomial 1021, MSB first."""
    crc = 0xFFFF
    for value in bytearray(data):
        for mask in (128, 64, 32, 16, 8, 4, 2, 1):
            most_significant = bool(crc & 0x8000)
            crc = (crc << 1) & 0xFFFF
            if most_significant:
                crc ^= 0x1021
            if value & mask:
                crc ^= 0x1021
    return int(crc)


def _int32_little_endian(values):
    unsigned = (int(values[0]) | (int(values[1]) << 8)
                | (int(values[2]) << 16) | (int(values[3]) << 24))
    if unsigned & 0x80000000:
        unsigned -= 0x100000000
    return int(unsigned)


def parse_ft_frame(frame):
    """Return [Fx,Fy,Fz,Mx,My,Mz] using the MATLAB raw/1000 rule."""
    frame = bytearray(frame)
    if len(frame) != FRAME_SIZE:
        raise ValueError("HPS-FT060E frame must contain 34 bytes")
    values = []
    for axis_index in range(6):
        start = 6 + 4 * axis_index
        values.append(_int32_little_endian(frame[start:start + 4]) / 1000.0)
    return values


class FrameParser(object):
    """Incremental resynchronizing 34-byte HPS frame extractor."""
    def __init__(self):
        self.buffer = bytearray()

    @staticmethod
    def _header_index(data):
        for index in range(max(0, len(data) - 2)):
            if tuple(data[index:index + 3]) == FRAME_HEADER:
                return index
        return -1

    def reset(self):
        self.buffer = bytearray()

    def feed(self, new_bytes):
        self.buffer.extend(bytearray(new_bytes))
        frames = []
        crc_error_count = 0
        while True:
            if len(self.buffer) < 3:
                break
            header_index = self._header_index(self.buffer)
            if header_index < 0:
                if len(self.buffer) > 2:
                    self.buffer = self.buffer[-2:]
                break
            if header_index > 0:
                del self.buffer[:header_index]
            if len(self.buffer) < FRAME_SIZE:
                break
            candidate = self.buffer[:FRAME_SIZE]
            if tuple(candidate[32:34]) != FRAME_TAIL:
                del self.buffer[0]
                continue
            calculated = crc16_ccitt(candidate[3:30])
            received = int(candidate[30]) | (int(candidate[31]) << 8)
            if calculated != received:
                crc_error_count += 1
                del self.buffer[0]
                continue
            frames.append(bytearray(candidate))
            del self.buffer[:FRAME_SIZE]
        return frames, crc_error_count
