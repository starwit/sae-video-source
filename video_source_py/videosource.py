import logging

logging.basicConfig(format='%(asctime)s %(name)-15s %(levelname)-8s %(processName)-10s %(message)s')
root_logger = logging.getLogger(__name__)

import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import pybase64
import valkey
from prometheus_client import Counter, Histogram, Summary
from visionapi.common_pb2 import GeoCoordinate, MessageType
from visionapi.sae_pb2 import PositionMessage, SaeMessage, Shape, VideoFrame
from google.protobuf import json_format

from .config import VideoSourceConfig
from .framegrabber import FrameGrabber, scaled_size

FRAME_COUNTER = Counter('video_source_frame_counter', 'The number of frames the video source has retrieved from the grabber')
GET_DURATION = Histogram('video_source_get_duration', 'The time it takes from the call of get() until the proto object is returned',
                            buckets=(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.2))
WAIT_NEXT_FRAME_DURATION = Summary('video_source_wait_next_frame_duration', 'The time the video source waits for the next frame in order to meet the fps target')
PROTO_SERIALIZATION_DURATION = Summary('video_source_proto_serialization_duration', 'The time it takes to create a serialized output proto')


class VideoSource:
    def __init__(self, config: VideoSourceConfig):
        self.config = config
        root_logger.setLevel(self.config.log_level.value)
        self._logger = logging.getLogger(__name__)
        self._source_fps = None
        self._last_frame_ts = 0
        self._mask = None
        if self.config.mask_path is not None:
            self._mask = self._load_mask(self.config.mask_path)

        if config.jpeg_encode:
            from turbojpeg import TurboJPEG
            self._jpeg = TurboJPEG()
        
        self._valkey_client = valkey.Valkey(config.redis.host, config.redis.port)

    def _load_mask(self, path: Path) -> np.ndarray:
        '''Loads the mask image and returns a multiplier array of shape (h, w, 1), 
        which is 1 where the mask is white (255) and 0 everywhere else'''
        if not path.is_file():
            raise IOError(f'Could not open mask file at {path}')
        with av.open(str(path)) as container:
            mask_frame = next(container.decode(video=0))
            if self.config.scale_width > 0:
                width, height = scaled_size(mask_frame.width, mask_frame.height, self.config.scale_width)
                mask = mask_frame.to_ndarray(format='gray', width=width, height=height, interpolation='POINT')
            else:
                mask = mask_frame.to_ndarray(format='gray')
        return (mask == 255).astype(np.uint8)[:, :, np.newaxis]
    
    def start(self):
        self._framegrabber = FrameGrabber(uri=self.config.uri,
                                          reconnect_backoff_time=self.config.reconnect_backoff_time,
                                          username=self.config.username,
                                          password=self.config.password,
                                          scale_width=self.config.scale_width)

    def __call__(self, *args, **kwargs) -> Any:
        return self.get()

    @GET_DURATION.time()
    def get(self):
        self._source_fps = self._framegrabber.source_fps
        self._wait_next_frame()

        frame = self._framegrabber.get_frame()
        if frame is None:
            return None
        
        FRAME_COUNTER.inc()

        self._last_frame_ts = time.time()

        self._apply_mask(frame)
        
        return self._to_proto(frame)

    def close(self):
        self._framegrabber.stop()

    @PROTO_SERIALIZATION_DURATION.time()
    def _to_proto(self, frame):
        msg = SaeMessage()
        msg.frame.source_id = self.config.id
        msg.frame.timestamp_utc_ms = time.time_ns() // 1_000_000
        msg.frame.shape.height = frame.shape[0]
        msg.frame.shape.width = frame.shape[1]
        msg.frame.shape.channels = frame.shape[2]
        if self.config.jpeg_encode:
            msg.frame.frame_data_jpeg = self._jpeg.encode(frame, quality=self.config.jpeg_quality)
        else:
            msg.frame.frame_data = frame.tobytes()
        
        if self.config.camera_position_source is not None:        
            position = self._get_location(msg.frame)
            if position is not None:
                msg.frame.camera_location.CopyFrom(position)
            else:
                if not self.config.camera_position_source.drop_frames_if_no_position:
                    self._logger.debug('no position data - forwarding frame without position')
                else:
                    self._logger.error('no position data - dropping frame')
                    return None

        msg.type = MessageType.SAE

        return msg.SerializeToString()
    
    @WAIT_NEXT_FRAME_DURATION.time()
    def _wait_next_frame(self):
        if self.config.max_fps > 0:
            current_time = time.time()

            wait_target = self._last_frame_ts + 1/self.config.max_fps
            time_to_sleep = wait_target - current_time
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    def _apply_mask(self, frame):
        if self._mask is not None:
            # Sets all pixels to 0 where the mask is not white (in place)
            np.multiply(frame, self._mask, out=frame)
            
    def _get_location(self, frame) -> GeoCoordinate:
        streamPositionMessage = self._valkey_client.xrevrange(self.config.camera_position_source.stream_id, count=1)
        positionMessage = PositionMessage()
        if len(streamPositionMessage) > 0:
            decodedPositionMessage = pybase64.b64decode(streamPositionMessage[0][1][b'proto_data_b64'])
            positionMessage.ParseFromString(decodedPositionMessage)
        else:
            self._logger.warning("Could not retrieve PositionMessage")
            positionMessage.fix = False
        
        if positionMessage.fix == False:
            self._logger.debug('No position fix')
            return None
        
        time_skew = abs(positionMessage.timestamp_utc_ms - frame.timestamp_utc_ms)
        if time_skew > self.config.camera_position_source.max_position_skew:
            self._logger.debug('Position data and frame timestamp differ more than ' + str(self.config.camera_position_source.max_position_skew))
            return None
        result = GeoCoordinate()
        result.latitude = positionMessage.geo_coordinate.latitude
        result.longitude = positionMessage.geo_coordinate.longitude
        self._logger.debug(f"Add position {json_format.MessageToJson(result, indent=None)}, time_skew={time_skew} ms")
        return result