import numpy as np
import cv2

input_keys = ['hand_detection', 'contours']
def process(inputs):
  previous_metadata = inputs['scene_metadata'] if 'scene_metadata' in inputs and inputs['scene_metadata'] is not None else {}
  inputs = {key: inputs[key] for key in input_keys if key in inputs and inputs[key] is not None}
  if len(inputs) != len(input_keys):
    return None, None
  
  outputs = {}

  # Contour
  outputs['contours'] = []
  for contour in sorted(inputs['contours'], key=cv2.contourArea, reverse=True):
    try:
      area = cv2.contourArea(contour)
      if area < 5000 or area > 20000:
        continue

      moments = cv2.moments(contour)
      position = (int(moments['m10'] / moments['m00']), int(moments['m01'] / moments['m00']))
      outputs['contours'].append({
        'position': position,
        'area': area,
      })
    except Exception as e:
      print(f"Error processing contour: {e}")
      continue

  # Hand Detection
  outputs['hands'] = []
  for hand_data in inputs['hand_detection']:
    if hand_data is not None and hand_data['valid']:
      # Calculate hand rotation delta
      rotation_delta = 0
      if hand_data['fingers'] > 3 and 'hand_direction' in previous_metadata:

        # Get signed angle between previous and current hand direction
        prev_direction = previous_metadata['hand_direction']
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
          rotation_delta = angle_diff
        
      outputs['hands'].append({
        'position': np.array([*hand_data['position'], hand_data['depth']]).astype(np.uint16),
        'fingers': hand_data['fingers'],
        'direction': hand_data['hand_direction'],
        'rotation_delta': rotation_delta
      })
  return outputs, None