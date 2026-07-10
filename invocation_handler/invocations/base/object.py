import time
import numpy as np
import cv2

class Object:
  def __init__(self, name, position):
    self.name = name
    self.position = np.array(position).astype(np.float64)
    self.orbital_offset = np.zeros(3)
    self.target_position = np.array(position)
    self.move_speed = 0.1 
    self.orbit_target = np.array(position).astype(np.float64)
    self.frame = None

    self.rotation_offset = -1

  def move_to(self, new_position, speed=100):
    self.target_position = np.array(new_position)
    self.move_speed = speed

  def orbit_around(self, angle_degrees, radius, rotation_offset=0):
    if self.rotation_offset == -1:
      self.rotation_offset = rotation_offset
    angle_radians = (time.time() * (angle_degrees * np.pi / 180.0)) % (2 * np.pi) + self.rotation_offset
    print(angle_radians)
    orbit_x = radius * np.cos(angle_radians)
    orbit_z = radius * np.sin(angle_radians)
    self.orbital_offset = np.array([orbit_x, 0, orbit_z])

  def update(self, delta_time):
    direction = (self.target_position - self.position) * [1.0, 1.0, 10.0]
    distance = np.linalg.norm(direction)
    if distance > 0:
      direction_normalized = direction / distance
      step = min(self.move_speed * delta_time, distance)
      self.position += direction_normalized * step
  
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
