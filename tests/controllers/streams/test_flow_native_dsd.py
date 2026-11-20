"""Tests for choosing native DSD, DoP or PCM for DSD files, and for native DSD flows."""

from __future__ import annotations

import struct
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.enums import ContentType, MediaType, StreamType
from music_assistant_models.errors import AudioError
from music_assistant_models.media_items import AudioFormat

from music_assistant.constants import (
    CONF_DSD_DOP,
    CONF_DSD_OUTPUT,
    CONF_FLOW_MODE_SAMPLE_RATE,
    FLOW_MODE_SAMPLE_RATE_SMART,
)
from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.helpers.dsd import is_native_dsd_format, native_dsd_flow_format

DOP_RATES = [(44100, 24), (48000, 24), (96000, 24), (176400, 24), (192000, 24), (352800, 24)]
DSD64_PROBED = 352800  # the library reports DSD at DSD rate / 8
DSD128_PROBED = 705600


def _audio(values: Mapping[str, object]) -> StreamsAudio:
    """Return a StreamsAudio whose players all have the given (raw) config values."""
    audio = StreamsAudio(MagicMock())
    audio.mass.config.get_player_dsp_config = MagicMock(  # type: ignore[method-assign]
        return_value=MagicMock(enabled=False)
    )
    audio.mass.config.get_raw_player_config_value = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda _player_id, key, default=None: values.get(key, default)
    )
    return audio


def _player(*, native_rates: tuple[int, ...] = (88200, 176400), members: int = 1) -> MagicMock:
    player = MagicMock()
    player.player_id = "player"
    player.group_members = [f"member-{index}" for index in range(members)]
    player.get_supported_sample_rates = MagicMock(return_value=DOP_RATES)
    player.supports_dop_output = MagicMock(return_value=True)
    player.supports_native_dsd_output = MagicMock(side_effect=lambda rate: rate in native_rates)
    player.config.get_value = MagicMock(
        side_effect=lambda key, default=None: (
            FLOW_MODE_SAMPLE_RATE_SMART if key == CONF_FLOW_MODE_SAMPLE_RATE else default
        )
    )
    return player


def _dsd(probed_rate: int = DSD64_PROBED, path: str = "/music/track.dsf") -> MagicMock:
    streamdetails = MagicMock()
    streamdetails.audio_format = AudioFormat(
        content_type=ContentType.DSF, sample_rate=probed_rate, bit_depth=8, channels=2
    )
    streamdetails.stream_type = StreamType.LOCAL_FILE
    streamdetails.path = path
    streamdetails.media_type = MediaType.TRACK
    streamdetails.duration = 0
    streamdetails.buffer = None
    return streamdetails


def _pcm(rate: int = 44100) -> MagicMock:
    streamdetails = MagicMock()
    streamdetails.audio_format = AudioFormat(
        content_type=ContentType.FLAC, sample_rate=rate, bit_depth=24, channels=2
    )
    streamdetails.stream_type = StreamType.LOCAL_FILE
    streamdetails.path = "/music/track.flac"
    streamdetails.media_type = MediaType.TRACK
    return streamdetails


def _track(streamdetails: MagicMock) -> MagicMock:
    track = MagicMock()
    track.queue_item_id = "item-2"
    track.queue_id = "queue"
    track.name = "Track"
    track.media_type = MediaType.TRACK
    track.streamdetails = streamdetails
    return track


NATIVE = {CONF_DSD_OUTPUT: "native"}
LEGACY_DOP_SWITCH = {CONF_DSD_DOP: True}


@pytest.mark.parametrize("values", [NATIVE, LEGACY_DOP_SWITCH])
async def test_native_dsd_is_chosen_when_the_player_takes_the_word_rate(
    values: dict[str, object],
) -> None:
    """Native mode (also the migrated DoP switch) picks native DSD at DSD rate / 32."""
    fmt = await _audio(values).select_flow_pcm_format(_player(), start_streamdetails=_dsd())

    assert is_native_dsd_format(fmt)
    assert fmt.sample_rate == 88200


async def test_native_falls_back_to_dop_without_the_word_rate() -> None:
    """A player that does not take DSD128 natively gets it as DoP at 352.8 kHz."""
    fmt = await _audio(NATIVE).select_flow_pcm_format(
        _player(native_rates=(88200,)), start_streamdetails=_dsd(DSD128_PROBED)
    )

    assert not is_native_dsd_format(fmt)
    assert fmt.content_type == ContentType.PCM_F32LE
    assert fmt.sample_rate == 352800


async def test_dop_mode_never_sends_native_dsd() -> None:
    """With DoP chosen explicitly, a native capable player still gets DoP."""
    fmt = await _audio({CONF_DSD_OUTPUT: "dop", CONF_DSD_DOP: True}).select_flow_pcm_format(
        _player(), start_streamdetails=_dsd()
    )

    assert not is_native_dsd_format(fmt)
    assert fmt.sample_rate == 176400


async def test_off_decodes_to_pcm() -> None:
    """With DSD output off, a DSD file is decoded to PCM."""
    fmt = await _audio({CONF_DSD_OUTPUT: "off", CONF_DSD_DOP: True}).select_flow_pcm_format(
        _player(), start_streamdetails=_dsd()
    )

    assert not is_native_dsd_format(fmt)
    assert fmt.sample_rate not in (88200, 176400)


async def test_grouped_or_processed_player_gets_no_native_dsd() -> None:
    """Native DSD needs the player alone and without DSP, like DoP."""
    grouped = await _audio(NATIVE).select_flow_pcm_format(
        _player(members=2), start_streamdetails=_dsd()
    )
    assert not is_native_dsd_format(grouped)

    audio = _audio(NATIVE)
    audio.mass.config.get_player_dsp_config = MagicMock(  # type: ignore[method-assign]
        return_value=MagicMock(enabled=True)
    )
    processed = await audio.select_flow_pcm_format(_player(), start_streamdetails=_dsd())
    assert not is_native_dsd_format(processed)


async def test_overlay_gets_no_native_dsd() -> None:
    """An overlay is mixed into the flow, which native DSD can not survive."""
    fmt = await _audio(NATIVE).select_flow_pcm_format(
        _player(), start_streamdetails=_dsd(), overlay_active=True
    )

    assert not is_native_dsd_format(fmt)


async def test_remote_dsd_is_not_native() -> None:
    """Only local DSF files are read as DSD; anything else is decoded."""
    streamdetails = _dsd()
    streamdetails.stream_type = StreamType.HTTP
    fmt = await _audio(NATIVE).select_flow_pcm_format(_player(), start_streamdetails=streamdetails)

    assert not is_native_dsd_format(fmt)


def _restart(audio: StreamsAudio, track: MagicMock, flow_format: AudioFormat) -> bool:
    return audio._flow_stream_needs_restart(
        track,
        flow_format,
        [rate for rate, _ in DOP_RATES],
        FLOW_MODE_SAMPLE_RATE_SMART,
        is_first_track=False,
        dop_enabled=True,
        dop_players=[_player()],
        native_dsd_enabled=True,
    )


def test_gapless_dsd_at_the_same_rate_continues_the_native_flow() -> None:
    """A following DSD64 track keeps flowing at the same word rate, without a restart."""
    assert not _restart(_audio(NATIVE), _track(_dsd()), native_dsd_flow_format(88200))


def test_dsd_rate_change_restarts_the_native_flow() -> None:
    """A DSD128 track can not continue a DSD64 flow."""
    assert _restart(_audio(NATIVE), _track(_dsd(DSD128_PROBED)), native_dsd_flow_format(88200))


def test_pcm_track_restarts_the_native_flow() -> None:
    """PCM can never be put in a native DSD flow."""
    assert _restart(_audio(NATIVE), _track(_pcm(88200)), native_dsd_flow_format(88200))


def test_native_dsd_track_restarts_a_pcm_flow() -> None:
    """A DSD track that plays natively ends a PCM flow, even at a matching rate."""
    pcm_flow = AudioFormat(
        content_type=ContentType.PCM_S32LE, sample_rate=88200, bit_depth=32, channels=2
    )
    assert _restart(_audio(NATIVE), _track(_dsd()), pcm_flow)


def test_dop_flow_keeps_running_when_native_is_off() -> None:
    """With native disabled, a DSD64 track continues a DoP flow at 176.4 kHz."""
    audio = _audio({CONF_DSD_OUTPUT: "dop"})
    dop_flow = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=176400, bit_depth=32, channels=2
    )
    assert not audio._flow_stream_needs_restart(
        _track(_dsd()),
        dop_flow,
        [rate for rate, _ in DOP_RATES],
        FLOW_MODE_SAMPLE_RATE_SMART,
        is_first_track=False,
        dop_enabled=True,
        dop_players=[_player()],
        native_dsd_enabled=False,
    )


async def test_nothing_is_decoded_into_a_native_dsd_stream() -> None:
    """A PCM item (or one not flagged native) yields no audio in a native DSD flow."""
    audio = _audio(NATIVE)
    for item, native in ((_track(_pcm()), True), (_track(_dsd()), False)):
        chunks = [
            chunk
            async for chunk in audio.get_queue_item_stream(
                item, native_dsd_flow_format(88200), raise_on_error=False, native_dsd=native
            )
        ]
        assert chunks == []
        assert item.streamdetails.stream_error is True
    with pytest.raises(AudioError):
        async for _ in audio.get_queue_item_stream(
            _track(_dsd(DSD128_PROBED)), native_dsd_flow_format(88200), native_dsd=True
        ):
            pass


def _write_dsf(path: Path, left: bytes, right: bytes) -> None:
    """Write a minimal MSB-first stereo DSD64 DSF file (one block)."""
    block = 4096
    data = left + b"\x69" * (block - len(left)) + right + b"\x69" * (block - len(right))
    fmt_chunk = b"fmt " + struct.pack(
        "<QIIIIIIQI4x", 52, 1, 0, 2, 2, 2822400, 8, len(left) * 8, block
    )
    data_chunk = b"data" + struct.pack("<Q", 12 + len(data)) + data
    total = 28 + len(fmt_chunk) + len(data_chunk)
    path.write_bytes(b"DSD " + struct.pack("<QQQ", 28, total, 0) + fmt_chunk + data_chunk)


async def test_native_item_stream_reads_the_file_and_tracks_it(tmp_path: Path) -> None:
    """A native item is read straight from its DSF file and counted as a DSD stream."""
    path = tmp_path / "track.dsf"
    _write_dsf(path, bytes(range(8)), bytes(range(0x80, 0x88)))
    audio = _audio(NATIVE)
    audio._notify_provider_streamed = MagicMock()  # type: ignore[method-assign]
    item = _track(_dsd(path=str(path)))
    buffer = MagicMock()
    buffer.clear = AsyncMock()
    item.streamdetails.buffer = buffer
    seen: list[bool] = []

    chunks = []
    async for chunk in audio.get_queue_item_stream(
        item, native_dsd_flow_format(88200), native_dsd=True
    ):
        seen.append(audio.is_streaming_dsd("queue"))
        chunks.append(chunk)

    assert b"".join(chunks) == bytes([0, 1, 2, 3, 0x80, 0x81, 0x82, 0x83, 4, 5, 6, 7]) + bytes(
        [0x84, 0x85, 0x86, 0x87]
    )
    assert seen == [True]
    assert not audio.is_streaming_dsd("queue")
    # a warmed decoded-PCM buffer is released, never read
    buffer.clear.assert_awaited_once()
    assert item.streamdetails.buffer is None
    # the processing details describe the DSD words, in the queue's current session
    audio.mass.streams.audio_processing.update_item_dsd.assert_called_once_with(
        queue_id=item.streamdetails.queue_id,
        session_id=audio.mass.player_queues.queue_data_or_none.return_value.session_id,
        queue_item_id="item-2",
        dsd_format=native_dsd_flow_format(88200),
    )


def test_native_item_skips_the_audio_buffer_without_dop_rate() -> None:
    """An item that plays natively needs no buffer, even if its DoP rate is unsupported."""
    output = _player()
    output.get_supported_sample_rates = MagicMock(return_value=[(44100, 24), (48000, 24)])
    queue_player = _player()
    queue_player.player_id = "queue"
    queue_player.resolve_output_player = MagicMock(return_value=output)
    audio = _audio(NATIVE)
    audio.mass.players.get_player = MagicMock(  # type: ignore[method-assign]
        side_effect={"queue": queue_player}.get
    )
    audio.mass.player_queues.get = MagicMock(return_value=None)  # type: ignore[method-assign]

    assert audio.queue_item_plays_as_dsd(_track(_dsd())) is True
    output.supports_native_dsd_output = MagicMock(return_value=False)
    assert audio.queue_item_plays_as_dsd(_track(_dsd())) is False
