import numpy as np
import cv2

# https://opencv24-python-tutorials.readthedocs.io/en/latest/py_tutorials/py_imgproc/py_contours/py_table_of_contents_contours/py_table_of_contents_contours.html


valid_frames_threshold = 80
max_valid_frames = 300


input_keys = ['contours', 'depth']
def process(inputs):
  previous_hand_data = inputs['hand_detection'] if 'hand_detection' in inputs and inputs['hand_detection'] is not None else []

  inputs = {key: inputs[key] for key in input_keys if key in inputs and inputs[key] is not None}
  if len(inputs) != len(input_keys):
    return None, None
  
  outputs = []
  # Detect hands based on contour properties
  for contour in sorted(inputs['contours'], key=cv2.contourArea, reverse=True):
    try:
      area = cv2.contourArea(contour)
      if area < 5000 or area > 20000:
        continue

      moments = cv2.moments(contour)
      position = (int(moments['m10'] / moments['m00']), int(moments['m01'] / moments['m00']))

      hand_index = None
      hand_data = {
        'valid_frames': 10,
      }
      if len(previous_hand_data) > 0:
        for i, prev_hand in enumerate(previous_hand_data):
          prev_position = prev_hand['position']
          distance = np.linalg.norm(np.array(position) - np.array(prev_position))
          if distance < 50:
            hand_data = prev_hand
            hand_index = i
            break


      # epsilon = 0.005*cv2.arcLength(contour, True)
      # contour = cv2.approxPolyDP(contour, epsilon,True)
      hand_data.update({
        'contour': contour,
        'position': position,
        'area': area,
        'depth': inputs['depth'][position[1], position[0]] if inputs['depth'] is not None else None,
      })


      palm_radius = None
      finger_defects = []
      finger_directions = np.array([])
      fingers = 0
      try:
        # Get indices of convex hull points, then calculate convexity defects
        defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))

        # Draw points for convexity defects
        if defects is not None:
          for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0] # d is the distance from the farthest point to the convex hull
            start = tuple(contour[s][0]) # Start of defect
            end = tuple(contour[e][0]) # End of defect
            far = tuple(contour[f][0]) # Furthest point from convex hull within defect

            midpoint = ( (start[0] + end[0]) //2 , (start[1] + end[1]) //2 )
            start_end_distance = np.linalg.norm( np.array(start) - np.array(end) )
            finger_vector = np.array(midpoint) - np.array(far)
            length = np.linalg.norm( np.array(midpoint) - np.array(far) ) # better estimate of finger length
            direction = finger_vector / length if length > 0 else np.array([0, 0])

            palm_vector = np.array(far) - np.array(position)
            palm_direction = palm_vector / np.linalg.norm(palm_vector) if np.linalg.norm(palm_vector) > 0 else np.array([0, 0])

            palm_finger_alignment = np.dot(palm_direction, direction)
            if palm_finger_alignment < 0.5:
              continue # Ignore defects that are not aligned with the palm center


            if length < 20 or length > 100:
              continue # Ignore defects that are too short or too long to be fingers

            if start_end_distance / length > 2.5:
              continue # Ignore defects that are way too wide to be fingers

            new_palm_radius = np.linalg.norm( np.array(position) - np.array(far) )
            if palm_radius is None or new_palm_radius < palm_radius:
              palm_radius = new_palm_radius
            elif new_palm_radius > palm_radius * 1.5 or new_palm_radius < length * 0.5:
              continue # Ignore defects that are too far from the palm center

            fingers += 1
            finger_direction = (direction + palm_direction) / 2
            finger_directions = np.vstack([finger_directions, finger_direction]) if finger_directions.size else np.array([finger_direction])
            finger_defects.append((start, end, far, length, start_end_distance))
            
          if fingers > 0:
            fingers += 1
            hand_data['valid_frames'] += 5
            hand_data['valid_frames'] = min(hand_data['valid_frames'], max_valid_frames)
      except Exception as e:
        print(f"Error processing convexity defects: {e}")

      new_hand_direction = np.mean(finger_directions, axis=0) if finger_directions.size else np.array([0, 0])
      if 'hand_direction' in hand_data:
        new_hand_direction = hand_data['hand_direction'] * 0.85 + new_hand_direction * 0.15

      hand_data.update({
        'fingers': min(fingers, 5),
        'finger_defects': finger_defects,
        'hand_direction': new_hand_direction
      })
      if hand_index is not None:
        previous_hand_data[hand_index] = hand_data
      elif hand_data['fingers'] > 0:
        previous_hand_data.append(hand_data)
          
    except Exception as e:
      print(f"Error processing contour: {e}")
      continue
  
  for hand_data in previous_hand_data:
    if 'valid_frames' in hand_data:
      hand_data['valid_frames'] -= 1
      hand_data['valid'] = hand_data['valid_frames'] > valid_frames_threshold
  outputs = [hand_data for hand_data in previous_hand_data if hand_data['valid_frames'] > 0]
  
  return outputs, None