"""
Native DSD through a real aiosendspin PushStream and player role.

These tests drive the patched aiosendspin (native ``dsd`` codec) with the channel routing of
the Sendspin playback session, and check the bytes that reach the client's connection:
DSD_U32_BE words must arrive byte for byte, and a client that is not (or no longer) set to
native DSD must get nothing at all rather than DSD bits played as PCM.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import numpy as np
import pytest

pytest.importorskip("aiosendspin.server.roles.player.audio_transformers")
from aiosendspin.models.core import StreamStartMessage
from aiosendspin.models.player import (
    PLAYER_AUDIO_HEADER_SIZE,
    ClientHelloPlayerSupport,
    SupportedAudioFormat,
    pack_player_audio_header,
)
from aiosendspin.models.types import AudioCodec, Roles
from aiosendspin.server.audio import AudioFormat as SendspinAudioFormat
from aiosendspin.server.audio_transformers import TransformerPool
from aiosendspin.server.channels import MAIN_CHANNEL
from aiosendspin.server.client import SendspinClient
from aiosendspin.server.clock import LoopClock
from aiosendspin.server.push_stream import PushStream

if not hasattr(AudioCodec, "DSD"):
    pytest.skip("aiosendspin without native DSD", allow_module_level=True)

from music_assistant.providers.sendspin import playback as playback_module
from music_assistant.providers.sendspin.playback import SendspinPlaybackSession
from music_assistant.providers.sendspin.player import SendspinPlayer

WORD_RATE = 88200  # DSD64
DSD64 = SupportedAudioFormat(codec=AudioCodec.DSD, sample_rate=WORD_RATE, bit_depth=32, channels=2)
FLAC_48K = SupportedAudioFormat(codec=AudioCodec.FLAC, sample_rate=48000, bit_depth=24, channels=2)
DSD_SOURCE = SendspinAudioFormat(sample_rate=WORD_RATE, bit_depth=32, channels=2, sample_type="int")


def _server(loop: asyncio.AbstractEventLoop) -> MagicMock:
    server = MagicMock()
    server.loop = loop
    server.clock = LoopClock(loop)
    server.allow_noncompliant_clients = False
    server.is_external_player = MagicMock(return_value=False)
    return server


class _Group:
    """The parts of a SendspinGroup a PushStream and a player role use."""

    def __init__(self) -> None:
        self.clients: list[SendspinClient] = []
        self.transformer_pool = TransformerPool()
        self._push_stream: PushStream | None = None
        self.has_active_stream = False
        self.resolver: Any = lambda _player_id: MAIN_CHANNEL

    group_name = "group"

    def _publish_if_name_changed(self, previous: str) -> None:
        return

    def on_client_connected(self, client: SendspinClient) -> None:
        return

    def _register_client_events(self, client: SendspinClient) -> None:
        return

    def group_role(self, family: str) -> None:
        return None

    def get_channel_for_player(self, player_id: str) -> UUID:
        result: UUID = self.resolver(player_id)
        return result

    def on_role_format_changed(self, role: Any, *, resume_at_us: int | None = None) -> None:
        if self._push_stream is not None and not self._push_stream.is_stopped:
            self._push_stream.on_role_format_changed(role, resume_at_us=resume_at_us)


class _Connection:
    def __init__(self) -> None:
        self.sent_json: list[object] = []
        self.sent_binary: list[bytes] = []
        self.buffer_tracker: Any = None

    async def disconnect(self, *, retry_connection: bool = True) -> None:
        return

    def drop_pending_binary(self, roles: list[str] | None) -> None:
        return

    def send_message(self, message: object) -> None:
        self.sent_json.append(message)

    def send_role_message(self, role: str, message: object) -> None:
        self.sent_json.append(message)

    def send_binary(
        self,
        data: bytes,
        *,
        role: str,
        timestamp_us: int,
        message_type: int,
        buffer_end_time_us: int | None = None,
        buffer_byte_count: int | None = None,
        duration_us: int | None = None,
        player_audio_header: bool = False,
        epoch_exempt: bool = False,
    ) -> bool:
        if player_audio_header:
            data = pack_player_audio_header(timestamp_us, 0) + data
        self.sent_binary.append(data)
        if (
            self.buffer_tracker is not None
            and buffer_end_time_us is not None
            and buffer_byte_count is not None
        ):
            self.buffer_tracker.register(buffer_end_time_us, buffer_byte_count, duration_us or 0)
        return True

    def audio_payload(self) -> bytes:
        return b"".join(chunk[PLAYER_AUDIO_HEADER_SIZE:] for chunk in self.sent_binary)


def _connect(group: _Group, loop: asyncio.AbstractEventLoop) -> tuple[SendspinClient, _Connection]:
    client = SendspinClient(_server(loop), client_id="p1")
    client._group = group  # type: ignore[assignment]
    group.clients.append(client)
    conn = _Connection()
    hello = SimpleNamespace(
        client_id="p1",
        name="p1",
        device_info=None,
        artwork_support=None,
        visualizer_support=None,
        player_support=ClientHelloPlayerSupport(
            supported_formats=[FLAC_48K, DSD64], buffer_capacity=50_000_000
        ),
    )
    client.attach_connection(
        conn,  # type: ignore[arg-type]
        client_info=hello,  # type: ignore[arg-type]
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    client.mark_connected()
    role = client.role("player@v1")
    assert role is not None
    conn.buffer_tracker = role.get_buffer_tracker()
    return client, conn


def _session(client: SendspinClient, *, word_rate: int | None) -> SendspinPlaybackSession:
    """Build a playback session whose leader is the given client, routing like the real one."""
    role_holder = SimpleNamespace(_player_role=client.role("player@v1"))
    player = MagicMock()
    player.player_id = client.client_id
    player.api.group.clients = [client]
    player.native_dsd_ready = lambda rate: SendspinPlayer.native_dsd_ready(
        role_holder,  # type: ignore[arg-type]
        rate,
    )
    player.provider.server_api.get_client = lambda _pid: client
    session = SendspinPlaybackSession(player)
    session._dsd_word_rate = word_rate
    return session


def _dsd_words(seconds: float) -> bytes:
    """Return a recognisable DSD_U32_BE payload (random but fixed bytes)."""
    frames = int(WORD_RATE * seconds)
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, frames * 8, dtype=np.uint8).tobytes()


async def _push(stream: PushStream, data: bytes, fmt: SendspinAudioFormat, channel: UUID) -> None:
    stream.prepare_audio(data, fmt, channel_id=channel)
    await stream.commit_audio()


async def test_dsd_words_reach_the_client_byte_for_byte() -> None:
    """The bytes the session commits are exactly the DSD_U32_BE bytes on the wire."""
    loop = asyncio.get_running_loop()
    group = _Group()
    client, conn = _connect(group, loop)
    role = client.role("player@v1")
    session = _session(client, word_rate=WORD_RATE)
    group.resolver = session._resolve_channel_for_player
    assert role.set_preferred_format(  # type: ignore[union-attr]
        SendspinAudioFormat(sample_rate=WORD_RATE, bit_depth=32, channels=2), AudioCodec.DSD
    )
    req = role.get_audio_requirements()  # type: ignore[union-attr]
    assert req is not None
    assert req.channel_id == playback_module._NATIVE_DSD_CHANNEL
    stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)  # type: ignore[arg-type]
    group._push_stream = stream

    _, session_format = session._select_session_pcm_formats()
    assert session_format == DSD_SOURCE
    assert session_format.sample_type == "int"
    # 100 ms: four whole 25 ms encoder frames, so nothing is held back in the encoder
    payload = _dsd_words(0.1)
    await _push(stream, payload, session_format, playback_module._NATIVE_DSD_CHANNEL)

    starts = [m for m in conn.sent_json if isinstance(m, StreamStartMessage)]
    assert starts
    assert starts[-1].payload.player is not None
    assert starts[-1].payload.player.codec == AudioCodec.DSD
    assert starts[-1].payload.player.sample_rate == WORD_RATE
    assert starts[-1].payload.player.bit_depth == 32
    assert conn.audio_payload() == payload


async def test_client_that_left_dsd_gets_no_dsd_bits() -> None:
    """A client no longer set to DSD (any format change, or a recreated role) gets nothing."""
    loop = asyncio.get_running_loop()
    group = _Group()
    client, conn = _connect(group, loop)
    role = client.role("player@v1")
    session = _session(client, word_rate=WORD_RATE)
    group.resolver = session._resolve_channel_for_player
    assert role.set_preferred_format(  # type: ignore[union-attr]
        SendspinAudioFormat(sample_rate=WORD_RATE, bit_depth=32, channels=2), AudioCodec.DSD
    )
    stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)  # type: ignore[arg-type]
    group._push_stream = stream
    first = _dsd_words(0.1)
    await _push(stream, first, DSD_SOURCE, playback_module._NATIVE_DSD_CHANNEL)
    assert conn.audio_payload() == first

    # e.g. the role was recreated on a reconnect: the never persisted DSD format is gone
    assert role.set_preferred_format(None)  # type: ignore[union-attr]
    assert not role.streams_dsd  # type: ignore[union-attr]
    req = role.get_audio_requirements()  # type: ignore[union-attr]
    assert req is not None
    assert req.channel_id == playback_module._SILENT_CHANNEL
    sent_before = len(conn.sent_binary)

    for _ in range(3):
        await _push(stream, _dsd_words(0.1), DSD_SOURCE, playback_module._NATIVE_DSD_CHANNEL)
    await asyncio.sleep(0)

    assert len(conn.sent_binary) == sent_before


async def test_client_left_in_dsd_gets_no_pcm() -> None:
    """A PCM session never hands its audio to a role that is still set to native DSD."""
    loop = asyncio.get_running_loop()
    group = _Group()
    client, conn = _connect(group, loop)
    role = client.role("player@v1")
    assert role.set_preferred_format(  # type: ignore[union-attr]
        SendspinAudioFormat(sample_rate=WORD_RATE, bit_depth=32, channels=2), AudioCodec.DSD
    )
    pcm_session = _session(client, word_rate=None)
    group.resolver = pcm_session._resolve_channel_for_player
    stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)  # type: ignore[arg-type]
    group._push_stream = stream

    pcm = np.zeros(4800 * 2, dtype="<f4").tobytes()
    await _push(
        stream,
        pcm,
        SendspinAudioFormat(sample_rate=48000, bit_depth=32, channels=2, sample_type="float"),
        MAIN_CHANNEL,
    )

    assert conn.sent_binary == []


async def test_dsd_session_routes_nobody_else_to_dsd() -> None:
    """In a DSD session, a client other than the leader is routed to the silent channel."""
    loop = asyncio.get_running_loop()
    group = _Group()
    client, _ = _connect(group, loop)
    session = _session(client, word_rate=WORD_RATE)

    assert session._resolve_channel_for_player("someone-else") == playback_module._SILENT_CHANNEL
    # the leader itself is only routed to DSD while its role really is set to it
    assert session._resolve_channel_for_player("p1") == playback_module._SILENT_CHANNEL
