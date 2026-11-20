"""Tests for the audio processing details of DSD items streamed as native DSD or DoP."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
from music_assistant_models.audio_processing import (
    AudioDSPDetails,
    AudioFidelity,
    AudioOutputDetails,
    AudioProcessingChain,
    AudioQuality,
    AudioQueueProcessing,
)
from music_assistant_models.dsp import DSPState, ToneControlFilter
from music_assistant_models.enums import ContentType, CrossfadeMode, MediaType, StreamType
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.controllers.streams.audio_processing import (
    AudioOutputPlan,
    AudioProcessingManager,
    get_audio_quality,
)
from music_assistant.helpers.dsd import (
    dop_details_format,
    is_dsd_payload_format,
    native_dsd_flow_format,
    native_dsd_output_format,
)

DSD64_PROBED = 352800  # the library stores a DSF at DSD rate / 8: 2.8224 MHz
DSD64_WORD_RATE = 88200  # DSD rate / 32
DSD64_DOP_RATE = 176400  # DSD rate / 16


def _f32(sample_rate: int) -> AudioFormat:
    return AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=sample_rate, bit_depth=32, channels=2
    )


def _flac(sample_rate: int, bit_depth: int = 24) -> AudioFormat:
    return AudioFormat(
        content_type=ContentType.FLAC,
        codec_type=ContentType.FLAC,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        channels=2,
    )


def _dsf_streamdetails() -> StreamDetails:
    return StreamDetails(
        provider="filesystem_local",
        item_id="track.dsf",
        audio_format=AudioFormat(
            content_type=ContentType.DSF,
            codec_type=ContentType.DSD_LSBF_PLANAR,
            sample_rate=DSD64_PROBED,
            bit_depth=8,
            channels=2,
        ),
        media_type=MediaType.TRACK,
        stream_type=StreamType.LOCAL_FILE,
        path="/music/track.dsf",
    )


def _manager(flow_format: AudioFormat) -> tuple[AudioProcessingManager, StreamDetails]:
    """Return a manager with one queue item whose flow context has been reported."""
    mass = MagicMock()
    streamdetails = _dsf_streamdetails()
    queue_item = SimpleNamespace(queue_item_id="item-1", streamdetails=streamdetails)
    queue = SimpleNamespace(
        queue_id="queue-1", current_item=queue_item, next_item=None, current_index=0
    )
    queue_data = SimpleNamespace(session_id="session-1", items=[queue_item], queue=queue)
    mass.player_queues.get.return_value = queue
    mass.player_queues.get_item.return_value = queue_item
    mass.player_queues.queue_data_or_none.return_value = queue_data
    manager = AudioProcessingManager(mass)
    manager.start_session("queue-1", "session-1")
    # the flow reports its own format first, as it does for every item
    manager.update_item_context(
        "queue-1", "session-1", "item-1", AudioQueueProcessing(pcm_format=flow_format)
    )
    return manager, streamdetails


def _plan(
    input_format: AudioFormat,
    output_format: AudioFormat,
    dsp: AudioDSPDetails | None = None,
) -> AudioOutputPlan:
    return AudioOutputPlan(
        filter_params=[],
        output_details=AudioOutputDetails(
            player_ids=["player-1"],
            dsp=dsp or AudioDSPDetails(state=DSPState.DISABLED),
            output_format=output_format,
        ),
        input_format=input_format,
        handoff_format=input_format,
    )


def _publish_output(manager: AudioProcessingManager, plan: AudioOutputPlan) -> None:
    manager.update_output("player-1", plan, queue_id="queue-1", session_id="session-1")


def _native_chain() -> AudioProcessingChain:
    flow_format = native_dsd_flow_format(DSD64_WORD_RATE)
    manager, streamdetails = _manager(flow_format)
    manager.update_item_dsd("queue-1", "session-1", "item-1", flow_format)
    _publish_output(manager, _plan(flow_format, native_dsd_output_format(DSD64_WORD_RATE)))
    return cast("AudioProcessingChain", streamdetails.audio_processing)


def _dop_chain(
    output_format: AudioFormat | None = None, dsp: AudioDSPDetails | None = None
) -> AudioProcessingChain:
    flow_format = _f32(DSD64_DOP_RATE)
    manager, streamdetails = _manager(flow_format)
    manager.update_item_dsd("queue-1", "session-1", "item-1", dop_details_format(DSD64_DOP_RATE))
    _publish_output(manager, _plan(flow_format, output_format or _flac(DSD64_DOP_RATE), dsp))
    return cast("AudioProcessingChain", streamdetails.audio_processing)


def test_native_dsd_chain() -> None:
    """Native DSD publishes the DSD words as the shared format and a bit-perfect output."""
    chain = _native_chain()

    assert chain.input_fidelity.quality == AudioQuality.HI_RES
    assert chain.queue_processing == AudioQueueProcessing(
        pcm_format=native_dsd_flow_format(DSD64_WORD_RATE)
    )
    assert chain.queue_processing.pcm_format is not None
    assert chain.queue_processing.pcm_format.codec_type == ContentType.DSF
    assert chain.queue_processing.pcm_format.content_type == ContentType.PCM_S32BE
    assert len(chain.outputs) == 1
    output = chain.outputs[0]
    assert output.player_ids == ["player-1"]
    assert output.output_format == native_dsd_output_format(DSD64_WORD_RATE)
    assert output.output_format is not None
    assert output.output_format.content_type == ContentType.DSD_MSBF
    assert output.output_format.sample_rate == DSD64_WORD_RATE
    assert output.output_format.bit_depth == 32
    assert output.fidelity == AudioFidelity(quality=AudioQuality.HI_RES, bit_perfect=True)


def test_native_dsd_chain_serializes_for_the_frontend() -> None:
    """The DSD markers survive serialization: the frontend reads them from the dict."""
    data = _native_chain().to_dict()

    pcm_format = data["queue_processing"]["pcm_format"]
    assert (pcm_format["content_type"], pcm_format["codec_type"]) == ("s32be", "dsf")
    assert pcm_format["sample_rate"] == DSD64_WORD_RATE
    output = data["outputs"][0]
    assert output["output_format"]["content_type"] == "dsd_msbf"
    assert output["fidelity"] == {"quality": "hi_res", "bit_perfect": True}


def test_dop_chain() -> None:
    """DoP publishes 24-bit DoP words at the DoP rate and a bit-perfect FLAC output."""
    chain = _dop_chain()

    assert chain.input_fidelity.quality == AudioQuality.HI_RES
    assert chain.queue_processing is not None
    pcm_format = chain.queue_processing.pcm_format
    assert pcm_format == dop_details_format(DSD64_DOP_RATE)
    assert pcm_format is not None
    assert pcm_format.codec_type == ContentType.DSF
    assert (pcm_format.sample_rate, pcm_format.bit_depth) == (DSD64_DOP_RATE, 24)
    assert chain.queue_processing.normalization is None
    assert chain.queue_processing.crossfade_mode == CrossfadeMode.DISABLED
    assert chain.outputs[0].output_format == _flac(DSD64_DOP_RATE)
    assert chain.outputs[0].fidelity == AudioFidelity(quality=AudioQuality.HI_RES, bit_perfect=True)


@pytest.mark.parametrize(
    "output_format",
    [
        _flac(DSD64_DOP_RATE, bit_depth=16),  # the DoP words lose their low byte
        _flac(88200),  # resampled
        AudioFormat(
            content_type=ContentType.OPUS, sample_rate=DSD64_DOP_RATE, bit_depth=24, bit_rate=256
        ),
    ],
)
def test_dop_output_that_alters_the_words_is_not_bit_perfect(output_format: AudioFormat) -> None:
    """DoP only stays bit-perfect while the 24-bit words reach the player as they are."""
    chain = _dop_chain(output_format)

    assert chain.outputs[0].fidelity.bit_perfect is False


def test_dop_output_with_dsp_is_not_bit_perfect() -> None:
    """A DSP that changes samples breaks DoP, whatever the formats."""
    dsp = AudioDSPDetails(
        state=DSPState.ENABLED, filters=[ToneControlFilter(enabled=True, bass_level=2.0)]
    )

    assert _dop_chain(dsp=dsp).outputs[0].fidelity.bit_perfect is False


def test_native_dsd_to_a_pcm_output_is_not_bit_perfect() -> None:
    """Native DSD words only count as bit-perfect when the player receives DSD."""
    flow_format = native_dsd_flow_format(DSD64_WORD_RATE)
    manager, streamdetails = _manager(flow_format)
    manager.update_item_dsd("queue-1", "session-1", "item-1", flow_format)
    _publish_output(manager, _plan(flow_format, _flac(DSD64_WORD_RATE)))

    chain = cast("AudioProcessingChain", streamdetails.audio_processing)
    assert chain.outputs[0].fidelity.bit_perfect is False


def test_native_dsd_flow_context_alone_describes_dsd() -> None:
    """A native DSD flow is described as DSD before the item stream reports it."""
    flow_format = native_dsd_flow_format(DSD64_WORD_RATE)
    manager, streamdetails = _manager(flow_format)
    _publish_output(manager, _plan(flow_format, native_dsd_output_format(DSD64_WORD_RATE)))

    chain = cast("AudioProcessingChain", streamdetails.audio_processing)
    assert chain.queue_processing is not None
    assert chain.queue_processing.pcm_format == flow_format
    assert chain.outputs[0].fidelity == AudioFidelity(quality=AudioQuality.HI_RES, bit_perfect=True)


def test_flow_context_keeps_the_dsd_format() -> None:
    """A later context report of the flow does not turn a DSD item back into PCM."""
    flow_format = _f32(DSD64_DOP_RATE)
    manager, streamdetails = _manager(flow_format)
    manager.update_item_dsd("queue-1", "session-1", "item-1", dop_details_format(DSD64_DOP_RATE))
    _publish_output(manager, _plan(flow_format, _flac(DSD64_DOP_RATE)))

    manager.update_item_context(
        "queue-1",
        "session-1",
        "item-1",
        AudioQueueProcessing(pcm_format=flow_format),
        alters_audio=True,  # a fade-in, which DSD bypasses
    )

    chain = cast("AudioProcessingChain", streamdetails.audio_processing)
    assert chain.queue_processing is not None
    assert chain.queue_processing.pcm_format == dop_details_format(DSD64_DOP_RATE)
    assert chain.outputs[0].fidelity.bit_perfect is True


def test_decoding_a_dsd_item_reports_pcm_again() -> None:
    """A DSD item that is decoded afterwards gets the regular PCM chain."""
    flow_format = _f32(DSD64_DOP_RATE)
    manager, streamdetails = _manager(flow_format)
    manager.update_item_dsd("queue-1", "session-1", "item-1", dop_details_format(DSD64_DOP_RATE))
    _publish_output(manager, _plan(flow_format, _flac(DSD64_DOP_RATE)))

    manager.update_item_runtime(
        "queue-1",
        "session-1",
        "item-1",
        input_format=_f32(DSD64_PROBED),
        pcm_format=flow_format,
        normalization=None,
        playback_speed=1.0,
    )

    chain = cast("AudioProcessingChain", streamdetails.audio_processing)
    assert chain.queue_processing is not None
    assert chain.queue_processing.pcm_format == flow_format
    assert not is_dsd_payload_format(chain.queue_processing.pcm_format)
    # decoded DSD resampled to the DoP rate is processed PCM, not the DSD bits
    assert chain.outputs[0].fidelity.bit_perfect is False


def test_decoded_dsd_without_dsd_report_is_unchanged() -> None:
    """A DSF decoded to PCM (no DSD report) keeps the regular decoded-sample comparison."""
    flow_format = _f32(DSD64_PROBED)
    manager, streamdetails = _manager(flow_format)
    _publish_output(manager, _plan(flow_format, _flac(DSD64_PROBED)))

    chain = cast("AudioProcessingChain", streamdetails.audio_processing)
    assert chain.queue_processing is not None
    assert chain.queue_processing.pcm_format == flow_format
    # the decoded samples reach the player at their own rate and depth, as before
    assert chain.outputs[0].fidelity == AudioFidelity(quality=AudioQuality.HI_RES, bit_perfect=True)


@pytest.mark.parametrize(
    "audio_format",
    [
        _dsf_streamdetails().audio_format,
        native_dsd_flow_format(DSD64_WORD_RATE),
        native_dsd_output_format(DSD64_WORD_RATE),
        dop_details_format(DSD64_DOP_RATE),
        AudioFormat(content_type=ContentType.DSF, sample_rate=44100, bit_depth=1),
    ],
)
def test_dsd_is_hi_res(audio_format: AudioFormat) -> None:
    """DSD is hi-res whatever the rate or bit depth of the frames carrying it."""
    assert get_audio_quality(audio_format) == AudioQuality.HI_RES


def test_dsd_payload_formats() -> None:
    """Only the formats that carry DSD bits in PCM frames are DSD payloads."""
    assert is_dsd_payload_format(native_dsd_flow_format(DSD64_WORD_RATE))
    assert is_dsd_payload_format(dop_details_format(DSD64_DOP_RATE))
    assert not is_dsd_payload_format(_f32(DSD64_DOP_RATE))
    assert not is_dsd_payload_format(native_dsd_output_format(DSD64_WORD_RATE))
    assert not is_dsd_payload_format(_dsf_streamdetails().audio_format)
    assert not is_dsd_payload_format(None)
