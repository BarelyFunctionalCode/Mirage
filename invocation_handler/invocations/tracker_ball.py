import numpy as np

from invocation_handler.invocations.base.shape import Shape

class TrackerBall(Shape):
  def __init__(self, position, size, color, name='TrackerBall'):
    super().__init__(name, 'circle', position, size, color)
    self.max_orbital_radius = 100
    self.min_orbital_speed = 1
    self.max_orbital_speed = 10
    self.last_orbit_target = np.array(self.orbit_target)

  def update(self, delta_time):
    # Update the orbital position
    direction = self.orbit_target - self.last_orbit_target
    target_move_delta = np.linalg.norm(direction)
    speed = self.max_orbital_speed * (1 - min(target_move_delta / 100, 1)) + self.min_orbital_speed  # Adjust speed based on target movement
    radius = self.max_orbital_radius * (1 - min(target_move_delta / 100, 1))  # Adjust radius based on target movement
    self.orbit_around(angle_degrees=speed, radius=radius)
    super().update(delta_time)

  def update_tracker_position(self, new_position, speed=0.1):
    self.last_orbit_target = np.array(self.orbit_target)
    self.orbit_target = np.array(new_position)
    self.move_to(new_position)