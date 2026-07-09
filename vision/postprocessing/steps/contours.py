import numpy as np
import cv2

input_keys = ['depth_presmoothed']
def process(inputs):
  inputs = {key: inputs[key] for key in input_keys if key in inputs and inputs[key] is not None}
  if len(inputs) != len(input_keys):
    return None, None
  
  
  outputs = inputs['depth_presmoothed'].copy()

  # Calculate desired edge detection thresholds based on depth range
  edge_in = 4
  edge_mm = edge_in * 25.4
  min_depth = np.min(outputs[outputs > 0])
  max_depth = np.max(outputs)
  uint8_mm_scale = 255 / (max_depth - min_depth)

  # Clean up depth data
  outputs = cv2.normalize(np.invert(outputs), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
  outputs = cv2.medianBlur(outputs, 3)
  
  # Force the edges of the image to be black, so that contours are not detected on the edges of the image (HOLY SHIT THIS CAUSED ISSUES FOR HOURS)
  outputs[0:2, :] = 0
  outputs[-2:, :] = 0
  outputs[:, 0:2] = 0
  outputs[:, -2:] = 0

  # Edge detection
  edges = cv2.Canny(outputs, uint8_mm_scale * edge_mm, uint8_mm_scale * edge_mm * 2, apertureSize=3, L2gradient=True)

  # Segment depth data by edges, then erode and threshold
  outputs[edges > 0] = 0
  outputs = cv2.erode(outputs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)), iterations=2)
  outputs = cv2.threshold(outputs, 100, 255, cv2.THRESH_BINARY)[1]
  debug_output = outputs.copy()

  # Calculate contours
  outputs = cv2.findContours((outputs), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
  outputs = [contour for contour in outputs if cv2.contourArea(contour) > 1000]

  if len(outputs) == 0:
    outputs = None
  return outputs, {"debug_data": debug_output}