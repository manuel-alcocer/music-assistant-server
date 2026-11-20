"""Tests for Sendspin player-specific processing plans."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from music_assistant_models.audio_processing import (
    AudioDSPDetails,
    AudioOutputDetails,
)
from music_assistant_models.dsp import DSPConfig
from music_assistant_models.enums import ContentType
from music_assistant_models.media_items import AudioFormat

from music_assistant.controllers.streams.audio_processing import AudioOutputPlan
from music_assistant.helpers.dsd import native_dsd_flow_format, native_dsd_output_format
from music_assistant.providers.sendspin.playback import SendspinPlaybackSession

if TYPE_CHECKING:
    import pytest


def test_empty_plan_does_not_require_transform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan without filters keeps the member on the shared Sendspin channel."""
    player = MagicMock(player_id="leader")
    player.mass.config.get_player_dsp_config.return_value = DSPConfig(enabled=False)
    player.mass.config.get_raw_player_config_value.return_value = "stereo"
    pcm_format = AudioFormat(
        content_type=ContentType.PCM_F32LE,
        sample_rate=48000,
        bit_depth=32,
        channels=2,
    )
    output_details = AudioOutputDetails(
        player_ids=["member"],
        dsp=AudioDSPDetails(),
        output_format=pcm_format,
    )
    output_plan = AudioOutputPlan(
        filter_params=[],
        output_details=output_details,
        input_format=pcm_format,
    )
    player.mass.streams.audio.get_player_output_plan.return_value = output_plan
    session = SendspinPlaybackSession(player)
    session._pcm_format = pcm_format
    session._queue_id = "queue-1"
    session._queue_session_id = "session-1"
    monkeypatch.setattr(session, "_get_member_output_format", lambda _player_id: pcm_format)

    config = session._read_pipeline_config("member")

    assert not config.requires_transform
    player.mass.streams.audio_processing.update_output.assert_called_once_with(
        "member",
        output_plan,
        queue_id="queue-1",
        session_id="session-1",
    )


def test_native_dsd_session_publishes_its_output() -> None:
    """A native DSD session publishes the DSD words the player receives, unfiltered."""
    player = MagicMock(player_id="leader")
    flow_format = native_dsd_flow_format(88200)
    output_plan = AudioOutputPlan(
        filter_params=[],
        output_details=AudioOutputDetails(
            player_ids=["leader"],
            dsp=AudioDSPDetails(),
            output_format=native_dsd_output_format(88200),
        ),
        input_format=flow_format,
    )
    player.mass.streams.audio.get_player_output_plan.return_value = output_plan
    session = SendspinPlaybackSession(player)
    session._dsd_word_rate = 88200
    session._pcm_format = flow_format
    session._queue_id = "queue-1"
    session._queue_session_id = "session-1"

    config = session._read_pipeline_config("leader")

    assert not config.requires_transform
    assert config.filter_params == ()
    player.mass.streams.audio.get_player_output_plan.assert_called_once_with(
        "leader",
        flow_format,
        native_dsd_output_format(88200),
        handoff_format=flow_format,
    )
    player.mass.streams.audio_processing.update_output.assert_called_once_with(
        "leader",
        output_plan,
        queue_id="queue-1",
        session_id="session-1",
    )
    # the player's DSP config is never read for native DSD
    player.mass.config.get_player_dsp_config.assert_not_called()
