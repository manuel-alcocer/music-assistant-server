"""Tests for native DSD sessions of Sendspin players: format switching and safety."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import AudioCodec
from aiosendspin.server.audio import AudioFormat as SendspinAudioFormat

if not hasattr(AudioCodec, "DSD"):
    pytest.skip("aiosendspin without native DSD", allow_module_level=True)

from music_assistant.helpers.dsd import native_dsd_flow_format
from music_assistant.providers.sendspin import playback as playback_module
from music_assistant.providers.sendspin.playback import SendspinPlaybackSession
from music_assistant.providers.sendspin.player import (
    CONF_PREFERRED_SENDSPIN_FORMAT,
    SENDSPIN_FORMAT_AUTOMATIC,
    SendspinPlayer,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

WORD_RATE = 88200
DSD64 = SupportedAudioFormat(codec=AudioCodec.DSD, sample_rate=WORD_RATE, bit_depth=32, channels=2)
DSD128 = SupportedAudioFormat(codec=AudioCodec.DSD, sample_rate=176400, bit_depth=32, channels=2)
FLAC_48K = SupportedAudioFormat(codec=AudioCodec.FLAC, sample_rate=48000, bit_depth=24, channels=2)
FLAC_176K = SupportedAudioFormat(
    codec=AudioCodec.FLAC, sample_rate=176400, bit_depth=24, channels=2
)
DSD64_FORMAT = SendspinAudioFormat(sample_rate=WORD_RATE, bit_depth=32, channels=2)


class _Role:
    """A player role that behaves like PlayerV1Role for format switching."""

    def __init__(self, formats: list[SupportedAudioFormat]) -> None:
        self.formats = formats
        self.streams_dsd = False
        self.preferred_format: SendspinAudioFormat | None = None
        self.preferred_codec: AudioCodec | None = None
        self.calls: list[tuple[Any, Any]] = []

    def get_supported_formats(self) -> list[SupportedAudioFormat]:
        return self.formats

    def set_preferred_format(self, audio_format: Any, codec: Any = None) -> bool:
        self.calls.append((audio_format, codec))
        if codec == AudioCodec.DSD:
            wanted = (audio_format.sample_rate, audio_format.bit_depth, audio_format.channels)
            if not any(
                f.codec == AudioCodec.DSD and (f.sample_rate, f.bit_depth, f.channels) == wanted
                for f in self.formats
            ):
                return False
            self.streams_dsd = True
            self.preferred_format, self.preferred_codec = audio_format, AudioCodec.DSD
            return True
        # any other call ends native DSD
        self.streams_dsd = False
        self.preferred_format, self.preferred_codec = audio_format, codec
        return True


def _player(
    role: _Role | None,
    *,
    config: str = SENDSPIN_FORMAT_AUTOMATIC,
    group_ids: tuple[str, ...] = ("p1",),
) -> SendspinPlayer:
    player = SendspinPlayer.__new__(SendspinPlayer)
    player._player_id = "p1"
    player.logger = MagicMock()
    player.mass = MagicMock()
    player._config = MagicMock()
    player._config.get_value = MagicMock(
        side_effect=lambda key, default=None: (
            config if key == CONF_PREFERRED_SENDSPIN_FORMAT else default
        )
    )
    player.api = MagicMock()
    player.api.group.clients = [MagicMock(client_id=cid) for cid in group_ids]
    player._test_role = role  # type: ignore[attr-defined]
    return player


@pytest.fixture(autouse=True)
def player_props() -> Any:
    """Patch the player properties that read the client and its config."""
    with (
        patch.object(
            SendspinPlayer,
            "_player_role",
            new_callable=PropertyMock,
            side_effect=lambda: None,
        ) as role_prop,
        patch.object(SendspinPlayer, "config", new_callable=PropertyMock) as config_prop,
        patch.object(SendspinPlayer, "display_name", new_callable=PropertyMock, return_value="P"),
    ):
        yield role_prop, config_prop


def _session_format(player: SendspinPlayer) -> SendspinAudioFormat | None:
    """Return the DSD format the player keeps for its session (not narrowed by mypy)."""
    return player._session_dsd_format


def _bind(player: SendspinPlayer, props: Any) -> None:
    role_prop, config_prop = props
    role_prop.side_effect = None
    role_prop.return_value = player._test_role  # type: ignore[attr-defined]
    config_prop.return_value = player._config


def test_native_dsd_needs_the_dsd_format_at_the_word_rate(player_props: Any) -> None:
    """Only a declared dsd format at exactly the word rate qualifies."""
    player = _player(_Role([FLAC_48K, DSD64]))
    _bind(player, player_props)

    assert player.supports_native_dsd_output(88200)
    assert not player.supports_native_dsd_output(176400)


def test_native_dsd_needs_the_player_alone(player_props: Any) -> None:
    """A client sharing its Sendspin group (stream) never gets native DSD."""
    player = _player(_Role([FLAC_48K, DSD64]), group_ids=("p1", "p2"))
    _bind(player, player_props)

    assert not player.supports_native_dsd_output(88200)


def test_native_dsd_needs_the_automatic_format(player_props: Any) -> None:
    """Like DoP, a pinned Sendspin format turns DSD output off."""
    player = _player(_Role([FLAC_48K, DSD64]), config="flac:48000:24:2")
    _bind(player, player_props)

    assert not player.supports_native_dsd_output(88200)


def test_dsd_listed_first_is_never_a_pcm_format(player_props: Any) -> None:
    """A client listing dsd first still negotiates PCM rates from its PCM codec."""
    player = _player(_Role([DSD64, DSD128, FLAC_48K, FLAC_176K]))
    _bind(player, player_props)

    assert player._top_codec_formats(player._test_role) == [FLAC_48K, FLAC_176K]  # type: ignore[attr-defined]
    assert player.get_supported_sample_rates() == [(48000, 24), (176400, 24)]
    assert player._top_codec_formats(_Role([DSD64])) == []  # type: ignore[arg-type]


async def test_session_on_a_dsd_item_switches_the_client_to_native_dsd(
    player_props: Any,
) -> None:
    """Following a first item that plays natively sets the DSD format, and nothing else."""
    role = _Role([FLAC_48K, DSD64])
    player = _player(role)
    _bind(player, player_props)
    player.mass.streams.audio.select_flow_pcm_format = AsyncMock(  # type: ignore[method-assign]
        return_value=native_dsd_flow_format(WORD_RATE)
    )

    await player.follow_session_sample_rate(MagicMock())

    assert role.calls == [(DSD64_FORMAT, AudioCodec.DSD)]
    assert player.native_dsd_ready(WORD_RATE)
    assert not player.native_dsd_ready(176400)


async def test_config_change_during_dsd_keeps_the_client_in_dsd(player_props: Any) -> None:
    """Re-applying the format (config change, recreated role) keeps the session's DSD format."""
    role = _Role([FLAC_48K, DSD64])
    player = _player(role)
    _bind(player, player_props)
    player._session_dsd_format = DSD64_FORMAT

    await player._apply_preferred_format()

    assert role.calls[0] == (DSD64_FORMAT, AudioCodec.DSD)
    assert role.streams_dsd


async def test_client_without_dsd_returns_to_pcm(player_props: Any) -> None:
    """A role that refuses DSD (e.g. reconnected without it) gets its PCM format instead."""
    role = _Role([FLAC_48K])
    player = _player(role)
    _bind(player, player_props)
    player._session_dsd_format = DSD64_FORMAT

    await player._apply_preferred_format()

    assert _session_format(player) is None
    assert role.calls[-1] == (None, None)
    assert not role.streams_dsd


async def test_ending_the_session_restores_pcm(player_props: Any) -> None:
    """At the end of a DSD session the client is set back to its normal format."""
    role = _Role([FLAC_48K, DSD64])
    player = _player(role)
    _bind(player, player_props)
    player._session_dsd_format = DSD64_FORMAT
    assert role.set_preferred_format(DSD64_FORMAT, AudioCodec.DSD)

    await player.end_native_dsd_session()

    assert not role.streams_dsd
    assert role.calls[-1] == (None, None)


async def test_invalid_pinned_format_never_leaves_dsd_on(player_props: Any) -> None:
    """An unparsable pinned format still takes the client out of native DSD."""
    role = _Role([FLAC_48K, DSD64])
    player = _player(role, config="dsd:88200:32:2")
    _bind(player, player_props)
    assert role.set_preferred_format(DSD64_FORMAT, AudioCodec.DSD)

    await player._apply_preferred_format()

    assert not role.streams_dsd


# -- playback session ---------------------------------------------------------------------


def _session(player: Any) -> SendspinPlaybackSession:
    session = SendspinPlaybackSession(player)
    session._dsd_word_rate = WORD_RATE
    return session


def _session_player(*, ready: bool = True, reapply: bool = False) -> MagicMock:
    player = MagicMock()
    player.player_id = "p1"
    player.api.group.clients = [MagicMock(client_id="p1")]
    player.native_dsd_ready = MagicMock(return_value=ready)
    player.reapply_native_dsd = MagicMock(return_value=reapply)
    player.end_native_dsd_session = AsyncMock()
    player.restart_native_dsd_session = MagicMock(return_value="restart-coro")
    player._session_dsd_format = DSD64_FORMAT
    return player


def test_session_formats_are_int32_at_the_word_rate() -> None:
    """The session hands the push stream 32-bit integers, never float, at the word rate."""
    ma_format, wire_format = _session(_session_player())._select_session_pcm_formats()

    assert ma_format == native_dsd_flow_format(WORD_RATE)
    assert (wire_format.sample_rate, wire_format.bit_depth, wire_format.channels) == (
        WORD_RATE,
        32,
        2,
    )
    assert wire_format.sample_type == "int"


def test_reconnected_client_is_switched_back_to_dsd() -> None:
    """A role that lost the DSD format is put back in it when it still takes it."""
    player = _session_player(ready=False, reapply=True)
    session = _session(player)

    assert session._native_dsd_output_ok()
    player.reapply_native_dsd.assert_called_once()
    player.mass.create_task.assert_not_called()


def test_client_that_no_longer_takes_dsd_stops_the_session() -> None:
    """No DSD for a client that can not be put back in it: routed to silence, then restarted."""
    player = _session_player(ready=False, reapply=False)
    session = _session(player)

    assert not session._native_dsd_output_ok()
    player.restart_native_dsd_session.assert_called_once()
    assert player.mass.create_task.call_args.args == ("restart-coro",)
    # even if the role would claim DSD again, this session sends it nothing any more
    player.native_dsd_ready.return_value = True
    assert session._resolve_channel_for_player("p1") == playback_module._SILENT_CHANNEL
    assert not session._native_dsd_output_ok()


def test_member_in_the_group_stops_native_dsd() -> None:
    """A second client in the group means the shared stream may carry no DSD."""
    player = _session_player(ready=True)
    player.api.group.clients = [MagicMock(client_id="p1"), MagicMock(client_id="p2")]
    session = _session(player)

    assert not session._native_dsd_output_ok()
    # the group join handler restarts the session as PCM, not this check
    player.restart_native_dsd_session.assert_not_called()
    assert session._resolve_channel_for_player("p1") == playback_module._SILENT_CHANNEL
    assert session._resolve_channel_for_player("p2") == playback_module._SILENT_CHANNEL


async def test_client_that_did_not_switch_gets_a_pcm_session() -> None:
    """When the client did not switch to DSD, the session falls back to PCM right away."""
    player = _session_player(ready=False)
    session = SendspinPlaybackSession(player)

    assert await session._select_native_dsd_word_rate() is None
    player.end_native_dsd_session.assert_awaited_once()


def _run_session(
    monkeypatch: pytest.MonkeyPatch, player: MagicMock, source: bytes
) -> tuple[SendspinPlaybackSession, MagicMock]:
    session = SendspinPlaybackSession(player)

    async def audio_source() -> AsyncIterator[bytes]:
        yield source

    player.mass.streams.get_stream = MagicMock(return_value=audio_source())
    push_stream = MagicMock()
    push_stream.is_stopped = False
    push_stream.commit_audio = AsyncMock(return_value=1_000_000)
    push_stream.sleep_to_limit_buffer = AsyncMock()
    push_stream.now_us = MagicMock(return_value=900_000)
    monkeypatch.setattr(session, "_get_start_streamdetails", MagicMock(return_value=None))
    monkeypatch.setattr(session, "_follow_session_sample_rate", AsyncMock())
    monkeypatch.setattr(session, "_is_live_source", MagicMock(return_value=False))
    monkeypatch.setattr(session, "_create_push_stream", MagicMock(return_value=push_stream))
    monkeypatch.setattr(session, "_refresh_member_mappings", AsyncMock())
    monkeypatch.setattr(session, "_snapshot_active_pipelines", AsyncMock(return_value=(set(), [])))
    monkeypatch.setattr(session, "_attach_task_exception_logger", MagicMock())
    monkeypatch.setattr(session, "_wait_for_buffer_drain", AsyncMock())
    monkeypatch.setattr(session, "_stop_push_stream", MagicMock())
    monkeypatch.setattr(session, "_clear_join_catchup", AsyncMock())
    monkeypatch.setattr(session, "_clear_member_pipelines", AsyncMock())
    return session, push_stream


async def test_dsd_session_pushes_untouched_words_then_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session pushes the stream's bytes as they are on the DSD channel, ends on 0x69."""
    player = _session_player(ready=True)
    source = bytes(range(256)) * (WORD_RATE * 8 // 256 // 4)  # ~0.25 s of DSD64 words
    session, push_stream = _run_session(monkeypatch, player, source)

    await session._run_playback(MagicMock())

    calls = push_stream.prepare_audio.call_args_list
    assert calls
    assert {call.kwargs["channel_id"] for call in calls} == {playback_module._NATIVE_DSD_CHANNEL}
    assert {call.args[1].sample_type for call in calls} == {"int"}
    pushed = b"".join(call.args[0] for call in calls)
    tail = pushed[len(source) :]
    assert pushed[: len(source)] == source
    assert tail
    assert set(tail) == {0x69}
    assert len(tail) % 8 == 0
    # the session ends by returning the client to PCM
    player.end_native_dsd_session.assert_awaited()
    assert session.native_dsd_word_rate is None


async def test_dsd_session_stops_pushing_once_the_client_left_dsd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the client is no longer in native DSD, no further DSD audio is committed."""
    player = _session_player(ready=True)
    source = bytes(WORD_RATE * 8)  # 1 s, ten 100 ms producer slices
    session, push_stream = _run_session(monkeypatch, player, source)
    commits = 0

    async def _commit() -> int:
        nonlocal commits
        commits += 1
        if commits == 2:
            # e.g. the client reconnected and its new role has no DSD format
            player.native_dsd_ready.return_value = False
        return 1_000_000

    push_stream.commit_audio = AsyncMock(side_effect=_commit)
    run = session._run_playback(MagicMock())
    # the restart task would cancel the session; here its short source just runs out
    await asyncio.wait_for(run, timeout=10)

    assert commits == 2
    assert push_stream.prepare_audio.call_count == 2
    player.restart_native_dsd_session.assert_called_once()
    player.end_native_dsd_session.assert_awaited()
