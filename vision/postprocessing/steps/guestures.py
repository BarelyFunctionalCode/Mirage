import numpy as np
import cv2

input_keys = ['hand_detection']
def process(inputs):
  previous_guesture_data = inputs['guestures'] if 'guestures' in inputs and inputs['guestures'] is not None else {}
  inputs = {key: inputs[key] for key in input_keys if key in inputs and inputs[key] is not None}
  if len(inputs) != len(input_keys):
    return None, None
  
  outputs = {}

  hand_data = inputs['hand_detection'][0] if len(inputs['hand_detection']) > 0 else None
  if hand_data is not None and hand_data['valid'] and hand_data['fingers'] > 3:
    if 'hand_direction' in previous_guesture_data:

      # Get signed angle between previous and current hand direction
      prev_direction = previous_guesture_data['hand_direction']
      curr_direction = hand_data['hand_direction']
      prev_angle = np.arctan2(prev_direction[1], prev_direction[0])
      curr_angle = np.arctan2(curr_direction[1], curr_direction[0])
      angle_diff = curr_angle - prev_angle
      # Normalize angle to range [-pi, pi]
      if angle_diff > np.pi:
        angle_diff -= 2 * np.pi
      elif angle_diff < -np.pi:
        angle_diff += 2 * np.pi

      # If the angle difference is small, consider it a valid gesture
      if angle_diff < np.pi / 4:
        outputs['hand_rotate'] = angle_diff
      
    outputs['hand_direction'] = hand_data['hand_direction']
  return outputs, None