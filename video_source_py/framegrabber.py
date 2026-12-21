import logging
import os
import time
import traceback
from collections import deque
from threading import Event, Thread
from typing import Optional

import av
import av.error
from prometheus_client import Counter, Gauge, Histogram
from pydantic import SecretStr

from .uri_utils import mask_password, with_credentials

FRAME_COUNTER = Counter('frame_grabber_frame_counter', 'The number of frames that were retrieved from the video stream')
FRAME_LOOP_DURATION = Histogram('frame_grabber_loop_duration', 'The time between two decoded frames',
                                buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0))
FATAL_ERROR = Gauge('frame_grabber_fatal_error', 'Is 1 if the frame grabber gave up due to a non-retryable error (e.g. authentication failure)')

# Errors that will not go away by retrying. Retrying these can even be harmful (e.g. lock the account on the device).
NON_RETRYABLE_ERRORS = (av.error.HTTPUnauthorizedError, av.error.HTTPForbiddenError)

# Generous open timeout: Many devices (and e.g. mediamtx) deliberately delay the response to a failed
# authentication. If we time out before it arrives, we cannot detect the auth error and would keep retrying.
OPEN_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 2.0


def scaled_size(width: int, height: int, target_width: int) -> tuple[int, int]:
    '''Returns (width, height) scaled to target_width, keeping the aspect ratio'''
    return target_width, max(1, round(height * target_width / width))


class FrameGrabber(Thread):
    def __init__(self, uri: str, reconnect_backoff_time: float = 1.0,
                 username: Optional[str] = None, password: Optional[SecretStr] = None, scale_width: int = 0) -> None:
        super().__init__(name=__name__, target=self._main_loop, daemon=True)
        self._frame_deque = deque(maxlen=2)
        self._stop_event = Event()

        # Never log self._uri, it may contain the password. Use self._log_uri / self._mask() instead.
        self._uri = with_credentials(uri, username, password.get_secret_value() if password is not None else None)
        self._log_uri = mask_password(self._uri)
        self._reconnect_backoff_time = reconnect_backoff_time
        self._scale_width = scale_width
        self._decoder_threads = int(os.environ.get('VIDEO_SOURCE_PARALLELISM', 1))

        self._logger = logging.getLogger(__name__)

        self._container = None
        self._source_fps = None
        self._failed = False
        FATAL_ERROR.set(0)

        self.start()

    # Always remember: This method is called from within the thread and must not be called outside
    def _main_loop(self):
        try:
            while not self._stop_event.is_set():
                try:
                    stream = self._open()
                    self._decode_loop(stream)
                    if self._stop_event.is_set():
                        break
                    self._logger.warning(f'Stream at {self._log_uri} ended. Reconnecting.')
                except NON_RETRYABLE_ERRORS as e:
                    self._logger.error(f'Non-retryable error on {self._log_uri}: {self._mask(e)}. Giving up (no further connection attempts). '
                                       'Fix the configuration / credentials and restart the video source.')
                    self._failed = True
                    FATAL_ERROR.set(1)
                    break
                except (av.error.FFmpegError, OSError) as e:
                    self._logger.warning(f'Error on source {self._log_uri}: {self._mask(e)}. Retrying in {self._reconnect_backoff_time}s.')
                finally:
                    self._close()
                self._stop_event.wait(self._reconnect_backoff_time)
        except Exception:
            self._logger.error(f'Unexpected error in frame grabber. Giving up.\n{self._mask(traceback.format_exc())}')
            self._failed = True
            FATAL_ERROR.set(1)
        finally:
            self._close()

    def _open(self):
        self._container = av.open(
            self._uri,
            options={'rtsp_transport': 'tcp'},
            timeout=(OPEN_TIMEOUT_S, READ_TIMEOUT_S),
        )
        stream = self._container.streams.video[0]
        stream.codec_context.thread_type = 'AUTO'
        stream.codec_context.thread_count = self._decoder_threads

        rate = stream.average_rate or stream.guessed_rate
        self._source_fps = float(rate) if rate else None

        self._logger.info(f'Successfully established connection to {self._log_uri}')
        self._logger.info(f'Detected source framerate: {self._source_fps:.3f} fps' if self._source_fps else 'Could not detect source framerate')
        self._logger.info(f'Detected source frame size: {stream.codec_context.width}x{stream.codec_context.height}')
        return stream

    def _mask(self, text) -> str:
        '''Removes the password from text (e.g. FFmpeg error messages contain the full uri)'''
        return str(text).replace(self._uri, self._log_uri)

    def _decode_loop(self, stream):
        last_frame_ts = time.time()
        for frame in self._container.decode(stream):
            if self._stop_event.is_set():
                return

            FRAME_LOOP_DURATION.observe(time.time() - last_frame_ts)
            last_frame_ts = time.time()

            FRAME_COUNTER.inc()

            self._frame_deque.append(self._to_ndarray(frame))

    def _to_ndarray(self, frame):
        '''Converts the frame to a bgr24 ndarray. If scale_width is set, also scales it (keeping the aspect ratio).'''
        if self._scale_width > 0:
            width, height = scaled_size(frame.width, frame.height, self._scale_width)
            # Convert to BGR at full resolution first, then scale. Scaling directly from the decoded (chroma-subsampled) frame
            # is faster, but visibly degrades color detail (swscale's chroma handling); this way matches cv2.INTER_AREA.
            return frame.reformat(format='bgr24').to_ndarray(width=width, height=height, interpolation='AREA')
        return frame.to_ndarray(format='bgr24')

    def _close(self):
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                self._logger.debug('Error while closing container', exc_info=True)
            self._container = None

    @property
    def source_fps(self):
        return self._source_fps

    @property
    def failed(self):
        '''True if the grabber has given up due to a non-retryable error'''
        return self._failed

    def get_frame(self):
        if self._stop_event.is_set():
            return None
        try:
            return self._frame_deque.popleft()
        except IndexError:
            return None

    def stop(self):
        self._stop_event.set()
        self.join(10)
