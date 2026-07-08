import time
import numpy as np
import cv2

class Object:
  def __init__(self, position, size, color):
    self.move_speed = 0.1 
    self.position = np.array(position)
    self.target_position = np.array(position)
    self.orbit_target = np.array(position)
    self.size = np.array(size)
    self.color = np.array(color)
    self.frame = self._generate_frame()

    self.rotation_offset = -1

  def move_to(self, new_position, speed=0.1):
    self.target_position = np.array(new_position)
    self.move_speed = speed

  def orbit_around(self, angle_degrees, radius, rotation_offset=0):
    if self.rotation_offset == -1:
      self.rotation_offset = rotation_offset
    angle_radians = np.radians(time.time() + self.rotation_offset) * angle_degrees
    new_x = self.orbit_target[0] + radius * np.cos(angle_radians)
    new_y = self.orbit_target[1]
    new_z = self.orbit_target[2] + radius * np.sin(angle_radians)
    self.move_to((new_x, new_y, new_z), angle_degrees)

  def update(self):
    direction = (self.target_position - self.position) * [1.0, 1.0, 10.0]
    distance = np.linalg.norm(direction)
    if distance > 0:
      direction_normalized = direction / distance
      step = min(self.move_speed, distance)
      self.position += (direction_normalized * step).astype(np.int16)
      self.position = np.round(self.position, 0).astype(np.int16)
      self.frame = self._generate_frame()

  def _generate_frame(self):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    size_depth_adjusted = (self.size * (1.0 - (self.position[2] / 2000.0))).astype(np.int16)
    top_left = np.clip(self.position[:2] - size_depth_adjusted // 2, 0, [639, 479])
    bottom_right = np.clip(self.position[:2] + size_depth_adjusted // 2, 0, [639, 479])
    cv2.rectangle(frame, tuple(top_left), tuple(bottom_right), tuple(self.color.tolist()), -1)
    return frame
  
  def render(self, base_frame, depth_data):
    base_mask = np.any(self.frame != [0, 0, 0], axis=-1)
    background_mask = (depth_data >= self.position[2])
    base_frame[base_mask & background_mask] = self.frame[base_mask & background_mask]

    # apply blur to foreground portion of object
    background_mask_dilated = cv2.dilate(background_mask.astype(np.uint8), (15,15), iterations=7).astype(bool)
    foreground_mask_dilated = cv2.dilate((~background_mask).astype(np.uint8), (15,15), iterations=7).astype(bool)
    if (base_frame[base_mask & foreground_mask_dilated & background_mask_dilated].size > 0):
      base_frame[base_mask & foreground_mask_dilated & background_mask_dilated] = cv2.blur(base_frame[base_mask & foreground_mask_dilated & background_mask_dilated], (5,5))
    
    # Debug: render blur mask on base_frame
    # base_frame[~(foreground_mask_dilated & background_mask_dilated)] = (0, 255, 0)

    return base_frame
