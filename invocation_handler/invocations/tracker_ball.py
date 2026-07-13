import math

from invocation_handler.math import Vector3
from invocation_handler.invocations.base.shape import Shape

class TrackerBall(Shape):
  def __init__(self, position, size, color, name='TrackerBall'):
    super().__init__(name, 'circle', position, size, color)

    self.max_orbital_radius = 100
    self.max_orbital_speed = 100

    self.move_force = 1000

    self.required_scene_metadata_keys = ['hands']

  def update(self, delta_time):
    # Update the orbital position
    # The closer the object is to the target position, the faster it should orbit
    current_movement_speed = self.velocity.magnitude
    self.orbit_speed = self.max_orbital_speed * min(max(1 - (current_movement_speed - 50) / 100, 0), 1)
    self.orbit_radius = self.max_orbital_radius * min(max(1 - (current_movement_speed - 50) / 100, 0), 1)

    # Update the position based on the target position
    distance = (self.target_cartesian_position - self.cartesian_position)
    force_factor = min((distance.magnitude + 50.0) / 200.0, 1.0)
    force = math.trunc(self.move_force * force_factor)
    self.apply_force(distance.normalized * force)

    super().update(delta_time)

  def update_scene_metadata(self, new_scene_metadata):
    # Grab new hand position data from the scene metadata and update the target position of the tracker ball
    hands = new_scene_metadata.get('hands')
    if hands is not None and len(hands) > 0:
      hand_position = hands[0]['position']
      self.target_cartesian_position = Vector3(hand_position)