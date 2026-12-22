import os
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pybase64
import pytest
import valkey
from testcontainers.core.container import DockerContainer
from testcontainers.core.network import Network
from testcontainers.core.wait_strategies import LogMessageWaitStrategy
from turbojpeg import TurboJPEG
from visionapi.sae_pb2 import SaeMessage

from .video_utils import decode_reference_frames, write_test_video

REPO_ROOT = Path(__file__).parents[2]

MEDIAMTX_IMAGE = os.environ.get('E2E_MEDIAMTX_IMAGE', 'bluenviron/mediamtx:1.18.0-ffmpeg')
VALKEY_IMAGE = os.environ.get('E2E_VALKEY_IMAGE', 'valkey/valkey:9-alpine')
VIDEO_SOURCE_IMAGE = os.environ.get('E2E_IMAGE')  # If not set, the image is built from the repository

SECURE_USER = 'e2e-user'
SECURE_PASSWORD = 's3cr3t@p#ss&w;rd'

# ffmpeg (inside the mediamtx container) loops the test video into the paths `test` and `secure` (the latter needs credentials to read).
# Everything is TCP only: by default ffmpeg publishes via UDP, which drops packets under load, corrupting the stream for all readers
# until the next keyframe (i.e. flaky tests, not caused by the video source).
PUBLISH = 'ffmpeg -hide_banner -loglevel error -re -stream_loop -1 -i /video/test.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://localhost:8554/'
MEDIAMTX_CONFIG = f'''
logLevel: info
rtsp: yes
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
authInternalUsers:
- user: any
  ips: ['127.0.0.1', '::1']
  permissions: [{{action: publish}}, {{action: read}}]
- user: any
  permissions: [{{action: read, path: test}}]
- user: {SECURE_USER}
  pass: "{SECURE_PASSWORD}"
  permissions: [{{action: read, path: secure}}]
paths:
  test:
    runOnInit: {PUBLISH}test
    runOnInitRestart: yes
  secure:
    runOnInit: {PUBLISH}secure
    runOnInitRestart: yes
'''


@dataclass
class OutputFrame:
    source_id: str
    timestamp_utc_ms: int
    image: np.ndarray


@dataclass
class RunResult:
    # Frames output after the settle time (steady state)
    frames: list[OutputFrame]
    logs: str = field(repr=False)
    # Frames output within the settle time after the first frame (startup: burst, drops, possibly glitches)
    startup_frames: list[OutputFrame] = field(default_factory=list)
    # Warnings / errors of the RTSP server during the run (e.g. dropped packets), to tell stream problems from video source bugs
    mediamtx_warnings: list[str] = field(default_factory=list)

    def describe(self) -> str:
        return f'mediamtx warnings during run: {self.mediamtx_warnings or "none"}'


@pytest.fixture(scope='session')
def test_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp('video') / 'test.mp4'
    write_test_video(path)
    return path


@pytest.fixture(scope='session')
def reference_frames(test_video) -> list[np.ndarray]:
    return decode_reference_frames(test_video)


@pytest.fixture(scope='session')
def network():
    with Network() as network:
        yield network


@pytest.fixture(scope='session')
def valkey_container(network):
    container = (DockerContainer(VALKEY_IMAGE)
                 .with_network(network)
                 .with_network_aliases('valkey')
                 .with_exposed_ports(6379)
                 .waiting_for(LogMessageWaitStrategy('Ready to accept connections')))
    with container:
        yield container


@pytest.fixture(scope='session')
def valkey_client(valkey_container) -> valkey.Valkey:
    client = valkey.Valkey(valkey_container.get_container_host_ip(), int(valkey_container.get_exposed_port(6379)))
    yield client
    client.close()


@pytest.fixture(scope='session')
def mediamtx(network, test_video):
    container = (DockerContainer(MEDIAMTX_IMAGE)
                 .with_network(network)
                 .with_network_aliases('mediamtx')
                 .with_copy_into_container(MEDIAMTX_CONFIG.encode(), '/mediamtx.yml')
                 .with_copy_into_container(test_video, '/video/test.mp4')
                 .waiting_for(LogMessageWaitStrategy("is publishing to path 'test'")))
    with container:
        # The secure path is started in parallel, give it a moment as well
        _wait_for_log(container, "is publishing to path 'secure'", timeout=20)
        yield container


def _wait_for_log(container: DockerContainer, message: str, timeout: float):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if message in _logs(container):
            return
        time.sleep(0.2)
    raise TimeoutError(f'{message!r} not found in container logs:\n{_logs(container)}')


def _logs(container: DockerContainer) -> str:
    stdout, stderr = container.get_logs()
    return stdout.decode(errors='replace') + stderr.decode(errors='replace')


@pytest.fixture(scope='session')
def video_source_image() -> str:
    if VIDEO_SOURCE_IMAGE:
        return VIDEO_SOURCE_IMAGE
    tag = 'sae-video-source-py:e2e'
    subprocess.run(['docker', 'build', '-t', tag, str(REPO_ROOT)], check=True)
    return tag


def _decode(fields: dict) -> SaeMessage:
    msg = SaeMessage()
    if b'proto_data_b64' in fields:
        msg.ParseFromString(pybase64.b64decode(fields[b'proto_data_b64']))
    else:
        msg.ParseFromString(fields[b'proto_data'])
    return msg


_jpeg = TurboJPEG()


def _to_image(msg: SaeMessage) -> np.ndarray:
    shape = (msg.frame.shape.height, msg.frame.shape.width, msg.frame.shape.channels)
    if msg.frame.frame_data_jpeg:
        image = _jpeg.decode(msg.frame.frame_data_jpeg)
        assert image.shape == shape, f'JPEG size {image.shape} does not match announced shape {shape}'
        return image
    return np.frombuffer(msg.frame.frame_data, dtype=np.uint8).reshape(shape)


@pytest.fixture(scope='session')
def run_video_source(network, valkey_container, valkey_client, mediamtx, video_source_image):
    '''Returns a context manager factory that runs the video source container with the given config (env vars).
    Within the context, `collect(n, settle_s)` reads frames from the output stream until there are n frames after the settle time.'''

    @contextmanager
    def run(env: dict, files: Optional[dict] = None):
        source_id = f'e2e-{uuid.uuid4().hex[:8]}'
        stream_key = f'videosource:{source_id}'
        container = (DockerContainer(video_source_image)
                     .with_network(network)
                     .with_env('ID', source_id)
                     .with_env('URI', 'rtsp://mediamtx:8554/test')
                     .with_env('REDIS__HOST', 'valkey')
                     .with_env('REDIS__PORT', '6379')
                     .with_env('LOG_LEVEL', 'INFO'))
        for key, value in env.items():
            container.with_env(key, str(value))
        for container_path, data in (files or {}).items():
            container.with_copy_into_container(data, container_path)

        mediamtx_log_offset = len(_logs(mediamtx))

        def collect(count: int, settle_s: float = 0, timeout: float = 30) -> RunResult:
            '''Collects frames until `count` frames output more than `settle_s` after the first frame have been read.
            Startup timing is inherently racy (connect, catching up with the live stream), so checks of the steady state
            should only look at frames after the settle time.'''
            frames = []
            last_id = '0-0'
            deadline = time.time() + timeout

            def settled(f: OutputFrame) -> bool:
                return f.timestamp_utc_ms >= frames[0].timestamp_utc_ms + settle_s * 1000

            while sum(map(settled, frames)) < count and time.time() < deadline:
                # The publisher trims the stream to 10 entries, so keep reading continuously
                response = valkey_client.xread({stream_key: last_id}, count=100, block=500)
                for _, entries in response:
                    for entry_id, fields in entries:
                        last_id = entry_id
                        msg = _decode(fields)
                        frames.append(OutputFrame(msg.frame.source_id, msg.frame.timestamp_utc_ms, _to_image(msg)))
            mediamtx_warnings = [line for line in _logs(mediamtx)[mediamtx_log_offset:].splitlines() if ' WAR ' in line or ' ERR ' in line]
            startup = [f for f in frames if not settled(f)]
            steady = [f for f in frames if settled(f)][:count]
            return RunResult(frames=steady, startup_frames=startup, logs=_logs(container), mediamtx_warnings=mediamtx_warnings)

        with container:
            container.collect = collect
            container.logs = lambda: _logs(container)
            try:
                yield container
            finally:
                valkey_client.delete(stream_key)

    return run
