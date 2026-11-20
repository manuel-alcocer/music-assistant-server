"""Tests for native DSD (DSD_U32_BE) packing of local DSF files."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from music_assistant_models.enums import ContentType
from music_assistant_models.media_items.audio_format import AudioFormat

from music_assistant.constants import CONF_DSD_DOP, CONF_DSD_OUTPUT
from music_assistant.helpers.dop import DoPError
from music_assistant.helpers.dsd import (
    DsdOutputMode,
    dsd_idle_words,
    get_dsd_output_mode,
    get_native_dsd_stream,
    get_native_dsd_word_rate,
    is_native_dsd_format,
    native_dsd_flow_format,
    pack_dsd_u32_be,
)

DSD64_RATE = 2822400
DSD64_WORD_RATE = 88200
BLOCK_SIZE = 4096


def _write_dsf(
    path: Path,
    left: bytes,
    right: bytes,
    *,
    lsb_first: bool = True,
    dsd_rate: int = DSD64_RATE,
) -> None:
    """Write a minimal stereo DSF file whose channels hold the given (stored) DSD bytes."""
    assert len(left) == len(right)
    valid = len(left)
    blocks = -(-valid // BLOCK_SIZE)
    data = bytearray()
    for index in range(blocks):
        for channel in (left, right):
            chunk = channel[index * BLOCK_SIZE : (index + 1) * BLOCK_SIZE]
            # the padding of the last block must never reach the player
            data += chunk + b"\xee" * (BLOCK_SIZE - len(chunk))
    fmt_chunk = b"fmt " + struct.pack(
        "<QIIIIIIQI4x", 52, 1, 0, 2, 2, dsd_rate, 1 if lsb_first else 8, valid * 8, BLOCK_SIZE
    )
    data_chunk = b"data" + struct.pack("<Q", 12 + len(data)) + bytes(data)
    total = 28 + len(fmt_chunk) + len(data_chunk)
    dsd_chunk = b"DSD " + struct.pack("<QQQ", 28, total, 0)
    path.write_bytes(dsd_chunk + fmt_chunk + data_chunk)


def _reverse_bits(value: int) -> int:
    return int(f"{value:08b}"[::-1], 2)


def _expected_u32_be(left: bytes, right: bytes) -> bytes:
    """Pack MSB-first bytes as DSD_U32_BE the slow way: one 4 byte word per channel per frame."""
    out = bytearray()
    for index in range(0, len(left), 4):
        out += left[index : index + 4] + right[index : index + 4]
    return bytes(out)


async def _collect(path: Path, word_rate: int = DSD64_WORD_RATE, seek: float = 0) -> bytes:
    return b"".join([chunk async for chunk in get_native_dsd_stream(str(path), word_rate, seek)])


def test_word_rate_is_dsd_rate_over_32() -> None:
    """The library reports DSD at DSD rate / 8; native DSD runs at DSD rate / 32."""
    for probed, word_rate in ((352800, 88200), (705600, 176400), (1411200, 352800)):
        fmt = AudioFormat(content_type=ContentType.DSF, sample_rate=probed, bit_depth=8)
        assert get_native_dsd_word_rate(fmt) == word_rate
    flac = AudioFormat(content_type=ContentType.FLAC, sample_rate=88200, bit_depth=24)
    assert get_native_dsd_word_rate(flac) is None


def test_native_format_never_equals_real_pcm() -> None:
    """The flow format of native DSD is told apart from 32-bit PCM at the same rate."""
    dsd = native_dsd_flow_format(DSD64_WORD_RATE)
    assert is_native_dsd_format(dsd)
    assert (dsd.sample_rate, dsd.bit_depth, dsd.channels) == (88200, 32, 2)
    assert dsd.pcm_sample_size == 88200 * 8
    for content_type in (ContentType.PCM_S32LE, ContentType.PCM_S32BE, ContentType.PCM_F32LE):
        pcm = AudioFormat(content_type=content_type, sample_rate=88200, bit_depth=32, channels=2)
        assert not is_native_dsd_format(pcm)
    # a probed real PCM stream may carry a codec type too, but never with the DSD container
    probed = AudioFormat(
        content_type=ContentType.PCM_S32LE,
        codec_type=ContentType.DSF,
        sample_rate=88200,
        bit_depth=32,
        channels=2,
    )
    assert not is_native_dsd_format(probed)
    assert not is_native_dsd_format(None)


def test_pack_interleaves_one_word_per_channel_oldest_byte_first() -> None:
    """Each frame is the next 4 bytes of the left channel, then the next 4 of the right."""
    left = bytes(range(0x01, 0x09))
    right = bytes(range(0x11, 0x19))
    dsd = np.frombuffer(left + right, dtype=np.uint8).reshape(2, -1)

    packed = pack_dsd_u32_be(dsd)

    assert packed == bytes.fromhex("01020304 11121314 05060708 15161718".replace(" ", ""))
    # read as big-endian words, the first (oldest) byte is the most significant one
    words = np.frombuffer(packed, dtype=">u4")
    assert [hex(word) for word in words] == ["0x1020304", "0x11121314", "0x5060708", "0x15161718"]


def test_pack_completes_a_partial_word_with_dsd_idle() -> None:
    """A trailing partial word is completed with 0x69, never with zeros."""
    left = bytes([0xA1, 0xA2, 0xA3, 0xA4, 0xA5])
    right = bytes([0xB1, 0xB2, 0xB3, 0xB4, 0xB5])
    dsd = np.frombuffer(left + right, dtype=np.uint8).reshape(2, -1)

    packed = pack_dsd_u32_be(dsd)

    assert packed == bytes.fromhex("a1a2a3a4 b1b2b3b4 a5696969 b5696969".replace(" ", ""))


def test_idle_words_are_dsd_idle() -> None:
    """Idle frames are the 0x69 pattern, a whole number of stereo words."""
    assert dsd_idle_words(3) == b"\x69" * 24
    assert dsd_idle_words(0) == b""


async def test_dsf_lsb_first_bits_are_reversed_to_msb_first(tmp_path: Path) -> None:
    """DSF stores the oldest bit in the LSB; DSD_U32_BE wants it in the MSB."""
    # oldest bit set only: stored as 0x01 in an LSB-first DSF, sent as 0x80
    left = bytes([0x01, 0x03, 0x0F, 0x55] * 2)
    right = bytes([0x80, 0xC0, 0xF0, 0xAA] * 2)
    path = tmp_path / "bits.dsf"
    _write_dsf(path, left, right)

    out = await _collect(path)

    msb_left = bytes(_reverse_bits(b) for b in left)
    msb_right = bytes(_reverse_bits(b) for b in right)
    assert out[:8] == bytes([0x80, 0xC0, 0xF0, 0xAA, 0x01, 0x03, 0x0F, 0x55])
    assert out == _expected_u32_be(msb_left, msb_right)


async def test_dsf_msb_first_is_kept(tmp_path: Path) -> None:
    """A DSF with MSB-first bit order (bits_per_sample 8) is passed on unchanged."""
    left = bytes([0x12, 0x34, 0x56, 0x78])
    right = bytes([0x9A, 0xBC, 0xDE, 0xF0])
    path = tmp_path / "msb.dsf"
    _write_dsf(path, left, right, lsb_first=False)

    assert await _collect(path) == left + right


async def test_dsf_blocks_are_deinterleaved_and_padding_dropped(tmp_path: Path) -> None:
    """Channel blocks become a continuous per-channel stream; the last block's padding goes."""
    rng = np.random.default_rng(1)
    valid = BLOCK_SIZE * 2 + 6  # two full blocks and a partial one, ending mid-word
    left = rng.integers(0, 256, valid, dtype=np.uint8).tobytes()
    right = rng.integers(0, 256, valid, dtype=np.uint8).tobytes()
    path = tmp_path / "blocks.dsf"
    _write_dsf(path, left, right, lsb_first=False)

    out = await _collect(path)

    padded_left = left + b"\x69\x69"
    padded_right = right + b"\x69\x69"
    assert out == _expected_u32_be(padded_left, padded_right)
    assert len(out) % 8 == 0
    assert b"\xee" not in out[-16:]


async def test_seek_starts_at_the_block_holding_the_position(tmp_path: Path) -> None:
    """Seeking starts at the DSF block that holds the position, still word-aligned."""
    blocks = 3
    left = b"".join(bytes([index]) * BLOCK_SIZE for index in range(blocks))
    right = b"".join(bytes([0x80 | index]) * BLOCK_SIZE for index in range(blocks))
    path = tmp_path / "seek.dsf"
    _write_dsf(path, left, right, lsb_first=False)
    seconds_per_block = BLOCK_SIZE * 8 / DSD64_RATE

    out = await _collect(path, seek=seconds_per_block * 1.5)

    assert out[:8] == bytes([1] * 4 + [0x81] * 4)
    assert len(out) == 2 * BLOCK_SIZE * 2


async def test_word_rate_must_match_the_file(tmp_path: Path) -> None:
    """A DSD128 file is not streamed at the DSD64 word rate."""
    path = tmp_path / "dsd128.dsf"
    _write_dsf(path, b"\x00" * 8, b"\x00" * 8, dsd_rate=DSD64_RATE * 2)

    with pytest.raises(DoPError):
        await _collect(path, word_rate=DSD64_WORD_RATE)
    assert len(await _collect(path, word_rate=DSD64_WORD_RATE * 2)) == 16


async def test_open_descriptor_is_read_and_left_open(tmp_path: Path) -> None:
    """A descriptor source is read with positional reads and not closed."""
    path = tmp_path / "fd.dsf"
    _write_dsf(path, b"\x01\x02\x03\x04", b"\x05\x06\x07\x08", lsb_first=False)
    fd = os.open(path, os.O_RDONLY)
    try:
        out = b"".join([chunk async for chunk in get_native_dsd_stream(fd, DSD64_WORD_RATE)])
        assert out == bytes(range(1, 9))
        assert os.fstat(fd)  # still open
    finally:
        os.close(fd)


def _mass_with(values: dict[str, object]) -> MagicMock:
    mass = MagicMock()
    mass.config.get_raw_player_config_value = MagicMock(
        side_effect=lambda _player_id, key, default=None: values.get(key, default)
    )
    return mass


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, DsdOutputMode.OFF),
        ({CONF_DSD_DOP: False}, DsdOutputMode.OFF),
        # the older "Send DSD as DoP" switch: native DSD, which falls back to DoP
        ({CONF_DSD_DOP: True}, DsdOutputMode.NATIVE),
        ({CONF_DSD_OUTPUT: "dop", CONF_DSD_DOP: True}, DsdOutputMode.DOP),
        ({CONF_DSD_OUTPUT: "off", CONF_DSD_DOP: True}, DsdOutputMode.OFF),
        ({CONF_DSD_OUTPUT: "native"}, DsdOutputMode.NATIVE),
        ({CONF_DSD_OUTPUT: "bogus", CONF_DSD_DOP: True}, DsdOutputMode.NATIVE),
    ],
)
def test_dsd_output_mode_migrates_the_dop_switch(
    values: dict[str, object], expected: DsdOutputMode
) -> None:
    """An unset dsd_output follows the legacy dsd_dop switch; an explicit one wins."""
    assert get_dsd_output_mode(_mass_with(values), "player") is expected
