import numpy as np
import cv2

from invocation_handler.invocations.base.object import Object

class Shape(Object):
  def __init__(self, name, shape, position, size, color):
    super().__init__(name, position)
    self.shape = shape
    
    self.size = np.array(size if isinstance(size, (list, tuple, np.ndarray)) else [size], dtype=np.int16)
    self.color = np.array(color)

    self.frame = self._generate_frame()

  def update(self, delta_time):
    super().update(delta_time)
    self.frame = self._generate_frame()

  def _generate_frame(self):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    round_position = np.round(self.position._vec).astype(np.int16)
    size_depth_adjusted = (self.size * (1.0 - (round_position[2] / 2000.0))).astype(np.int16)

    if self.shape == "rectangle":
      top_left = np.clip(round_position[:2] - size_depth_adjusted // 2, 0, [639, 479])
      bottom_right = np.clip(round_position[:2] + size_depth_adjusted // 2, 0, [639, 479])
      cv2.rectangle(frame, tuple(top_left), tuple(bottom_right), tuple(self.color.tolist()), -1)
    elif self.shape == "circle":
      radius = int(size_depth_adjusted[0] / 2)
      cv2.circle(frame, tuple(round_position[:2]), radius, tuple(self.color.tolist()), -1)
    return frame