"""
Native DSD output for local DSD files.

Native DSD sends the 1-bit DSD stream itself to a player that takes it, as ALSA's
``DSD_U32_BE`` layout: every frame carries one 32-bit word per channel (channels
interleaved), each word holding 32 consecutive DSD bits of that channel with the oldest
bit in the most significant bit of its first byte. The frame (word) rate is the DSD rate
/ 32, so DSD64 (2.8224 MHz) travels at 88.2 kHz, DSD128 at 176.4 kHz, DSD256 at
352.8 kHz and DSD512 at 705.6 kHz.

Inside Music Assistant the words travel in a 32-bit, 2-channel "PCM" container (see
`native_dsd_flow_format`), but they are never PCM: any decoding, mixing, resampling or
volume on the way turns them into full-scale noise, so callers must bypass all of that
and must only hand them to a player that was explicitly switched to native DSD.
"""

from __future__ import annotations

import asyncio
import os
from enum import StrEnum
from typing import TYPE_CHECKING

from music_assistant_models.enums import ContentType
from music_assistant_models.media_items.audio_format import AudioFormat

from music_assistant.constants import CONF_DSD_DOP, CONF_DSD_OUTPUT
from music_assistant.helpers.dop import (
    DSD_SILENCE_BYTE,
    DoPError,
    iter_dsf_msb_first,
    read_dsf_info_fd,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    import numpy as np

    from music_assistant.mass import MusicAssistant

# ffprobe (and therefore the library) reports a DSD stream at DSD rate / 8
_PROBED_DSD_RATE_DIVISOR = 8
DSD_WORD_BITS = 32
DSD_WORD_BYTES = DSD_WORD_BITS // 8
# marks the flow format as DSD_U32_BE words instead of PCM, see native_dsd_flow_format
_NATIVE_DSD_CODEC_TYPE = ContentType.DSF
_NATIVE_DSD_CONTENT_TYPE = ContentType.PCM_S32BE


class DsdOutputMode(StrEnum):
    """How a player wants local DSD files."""

    # decode to PCM
    OFF = "off"
    # DSD over PCM, for a DAC that detects it
    DOP = "dop"
    # native DSD when the player takes the DSD rate, else DoP, else PCM
    NATIVE = "native"


def get_dsd_output_mode(mass: MusicAssistant, player_id: str) -> DsdOutputMode:
    """
    Return the DSD output mode configured for a player.

    Players configured before the mode existed only have the ``dsd_dop`` boolean. Those that
    had it enabled get native DSD (which falls back to DoP), the others get PCM.

    :param mass: The Music Assistant instance.
    :param player_id: The player to look up.
    """
    value = mass.config.get_raw_player_config_value(player_id, CONF_DSD_OUTPUT, None)
    try:
        return DsdOutputMode(str(value))
    except ValueError:
        return legacy_dsd_output_mode(mass, player_id)


def legacy_dsd_output_mode(mass: MusicAssistant, player_id: str) -> DsdOutputMode:
    """
    Return the mode an unset ``dsd_output`` stands for, from the older ``dsd_dop`` option.

    :param mass: The Music Assistant instance.
    :param player_id: The player to look up.
    """
    if mass.config.get_raw_player_config_value(player_id, CONF_DSD_DOP, False) is True:
        return DsdOutputMode.NATIVE
    return DsdOutputMode.OFF


def get_native_dsd_word_rate(audio_format: AudioFormat) -> int | None:
    """
    Return the word rate a DSD source travels at as native DSD, or None if it is not DSD.

    :param audio_format: The (probed) audio format of the source.
    """
    if audio_format.content_type != ContentType.DSF or not audio_format.sample_rate:
        return None
    dsd_rate = audio_format.sample_rate * _PROBED_DSD_RATE_DIVISOR
    return dsd_rate // DSD_WORD_BITS


def native_dsd_flow_format(word_rate: int) -> AudioFormat:
    """
    Return the stream format that carries native DSD at the given word rate.

    It is a 32-bit stereo container whose frames are DSD_U32_BE words. The DSF codec type
    tells it apart from real 32-bit PCM, but only through `is_native_dsd_format`:
    AudioFormat equality ignores the codec type, so never compare formats to detect it.

    :param word_rate: The DSD rate / 32.
    """
    return AudioFormat(
        content_type=_NATIVE_DSD_CONTENT_TYPE,
        codec_type=_NATIVE_DSD_CODEC_TYPE,
        sample_rate=word_rate,
        bit_depth=DSD_WORD_BITS,
        channels=2,
    )


def is_native_dsd_format(audio_format: AudioFormat | None) -> bool:
    """
    Return whether a stream format carries native DSD words, see `native_dsd_flow_format`.

    :param audio_format: The format to check.
    """
    return (
        audio_format is not None
        and audio_format.codec_type == _NATIVE_DSD_CODEC_TYPE
        and audio_format.content_type == _NATIVE_DSD_CONTENT_TYPE
    )


def native_dsd_output_format(word_rate: int) -> AudioFormat:
    """
    Return the format a player receives native DSD in, for the audio processing details.

    The player gets the DSD_U32_BE words themselves (Sendspin codec ``dsd``): 32 DSD bits
    per channel and frame, oldest bit first, at the word rate.

    :param word_rate: The DSD rate / 32.
    """
    return AudioFormat(
        content_type=ContentType.DSD_MSBF,
        codec_type=ContentType.DSD_MSBF,
        sample_rate=word_rate,
        bit_depth=DSD_WORD_BITS,
        channels=2,
    )


def dop_details_format(dop_rate: int) -> AudioFormat:
    """
    Return the format that describes a DoP stream in the audio processing details.

    DoP carries 16 DSD bits per channel in the low bits of 24-bit PCM words at the DoP rate
    (DSD rate / 16). Like `native_dsd_flow_format`, the DSF codec type tells the DSD payload
    apart from real PCM. This format only describes the stream: it never carries audio.

    :param dop_rate: The DoP rate (DSD rate / 16).
    """
    return AudioFormat(
        content_type=ContentType.PCM_S24LE,
        codec_type=_NATIVE_DSD_CODEC_TYPE,
        sample_rate=dop_rate,
        bit_depth=24,
        channels=2,
    )


def is_dsd_payload_format(audio_format: AudioFormat | None) -> bool:
    """
    Return whether a format carries DSD bits in PCM frames (native DSD words or DoP).

    :param audio_format: The format to check, see `native_dsd_flow_format` and
        `dop_details_format`.
    """
    return (
        audio_format is not None
        and audio_format.codec_type == _NATIVE_DSD_CODEC_TYPE
        and audio_format.content_type.is_pcm()
    )


def dsd_idle_words(frames: int, channels: int = 2) -> bytes:
    """
    Return native DSD idle (the 0x69 pattern) for the given number of frames.

    :param frames: Number of DSD_U32_BE frames.
    :param channels: Number of channels.
    """
    return bytes([DSD_SILENCE_BYTE]) * (max(0, frames) * channels * DSD_WORD_BYTES)


def pack_dsd_u32_be(dsd: np.ndarray) -> bytes:
    """
    Pack MSB-first DSD bytes into interleaved DSD_U32_BE words.

    A trailing partial word is completed with the DSD idle pattern (0x69), never with
    zeros: all-zero DSD is a full-scale signal, not silence.

    :param dsd: uint8 array of shape (channels, bytes), MSB-first (oldest bit first).
    """
    import numpy as np  # noqa: PLC0415

    channels, length = dsd.shape
    if remainder := length % DSD_WORD_BYTES:
        dsd = np.concatenate(
            [
                dsd,
                np.full((channels, DSD_WORD_BYTES - remainder), DSD_SILENCE_BYTE, dtype=np.uint8),
            ],
            axis=1,
        )
    # (channels, words, 4) -> (words, channels, 4): one word per channel per frame
    return dsd.reshape(channels, -1, DSD_WORD_BYTES).transpose(1, 0, 2).tobytes()


async def get_native_dsd_stream(
    source: str | int,
    word_rate: int,
    seek_position: float = 0,
) -> AsyncGenerator[bytes]:
    """
    Stream a DSF file as native DSD, in DSD_U32_BE frames.

    :param source: Path to the DSF file, or an open descriptor of it. A descriptor is only
        read with positional reads and is left open for the caller to close.
    :param word_rate: The word rate of the consumer; it must be the DSD rate / 32.
    :param seek_position: Start position in seconds.
    """
    if isinstance(source, int):
        async for chunk in _get_native_dsd_stream_fd(source, str(source), word_rate, seek_position):
            yield chunk
        return
    fd = await asyncio.to_thread(os.open, source, os.O_RDONLY)
    try:
        async for chunk in _get_native_dsd_stream_fd(fd, source, word_rate, seek_position):
            yield chunk
    finally:
        os.close(fd)


async def _get_native_dsd_stream_fd(
    fd: int, name: str, word_rate: int, seek_position: float
) -> AsyncGenerator[bytes]:
    """
    Stream an open DSF file as native DSD, see `get_native_dsd_stream`.

    :param fd: Descriptor of the DSF file.
    :param name: Name of the file, for error messages.
    :param word_rate: The word rate of the consumer.
    :param seek_position: Start position in seconds.
    """
    info = await asyncio.to_thread(read_dsf_info_fd, fd, name)
    if info.channels != 2:
        raise DoPError("Native DSD streaming supports stereo DSD only")
    if info.dsd_rate != word_rate * DSD_WORD_BITS:
        raise DoPError(f"Word rate {word_rate} cannot carry DSD rate {info.dsd_rate}")
    async for dsd in iter_dsf_msb_first(fd, info, seek_position):
        yield pack_dsd_u32_be(dsd)
