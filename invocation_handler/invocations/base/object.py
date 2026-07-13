import numpy as np
import cv2

from invocation_handler.math import Vector3

GRAVITY = 3


class Object:
  def __init__(self, name, position, **kwargs):
    self.name = name

    self.last_cartesian_position = Vector3(position)
    self.cartesian_position = Vector3(position)
    self.target_cartesian_position = Vector3(self.cartesian_position)
    self.move_speed = 0.1 

    self.orbital_offset = Vector3.zero
    self.orbit_vector = Vector3.right
    self.orbit_radius = 0
    self.orbit_speed = 0

    self.use_gravity = kwargs.get('use_gravity', False)
    self.drag = kwargs.get('drag', 0.05)
    self.mass = kwargs.get('mass', 1.0)
    self.bounciness = kwargs.get('bounciness', 1.0)
    self.gravity_modifier = kwargs.get('gravity_modifier', 1.0)
    self.max_speed = kwargs.get('max_speed', 300.0)
    self.acceleration = Vector3.zero
    self.velocity = Vector3.zero
    self.position = Vector3(position)

    self.frame = None

  def update(self, delta_time):
    if self.orbit_radius > 0:
      orbital_vector_direction = self.orbital_offset.normalized if self.orbital_offset.magnitude > 0 else Vector3.right
      new_orbital_vector = orbital_vector_direction * self.orbit_radius
      self.orbital_offset = Vector3.rotate(new_orbital_vector, Vector3.zero, Vector3.up, np.radians(self.orbit_speed) * delta_time)

    self.physics_update(delta_time)
    self.position = self.cartesian_position + self.orbital_offset
  
  # Basic Physics Simulation
  def physics_update(self, delta_time):
    # Gravity constant acceleration
    if self.use_gravity:
      self.acceleration += Vector3.down * GRAVITY * self.gravity_modifier

    # Calculate velocity based off of acceleration and drag
    self.velocity += self.acceleration * delta_time
    self.velocity -= self.velocity * self.drag
    self.velocity = Vector3.clamp_magnitude(self.velocity, self.max_speed)
    self.last_cartesian_position = Vector3(self.cartesian_position)
    self.cartesian_position += self.velocity * delta_time

    self.acceleration = Vector3.zero
    
  # Apply a force to the object (acceleration = force / mass)
  def apply_force(self, force):
    self.acceleration += force / self.mass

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
