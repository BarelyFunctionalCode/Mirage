import numpy as np
import cv2

input_keys = ['depth_presmoothed']
max_detection_depth = 800

def process(inputs):
  inputs = {key: inputs[key] for key in input_keys if key in inputs}
  if len(inputs) != len(input_keys):
    return None, None
  
  
  outputs = inputs['depth_presmoothed'].copy()

  min_depth = np.min(outputs[outputs > 0])

  # Scale depth values from min_depth - max_detection_depth to 255-0, and set all other values to 0
  outputs = np.where( # TODO: Maybe make exponential
    (outputs < min_depth + max_detection_depth) & (outputs > 0),
    (1 - np.clip((outputs - min_depth) / max_detection_depth, 0.0, 1.0)) * 255,
    0
  ).astype(np.uint8)
  
  depth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
  outputs = cv2.medianBlur(outputs, 3)
  outputs = cv2.morphologyEx(outputs, cv2.MORPH_OPEN, depth_kernel, iterations=1)
  outputs = cv2.erode(outputs, depth_kernel, iterations=2)

  debug_output = outputs.copy()
  
  # Force the edges of the image to be black, so that contours are not detected on the edges of the image (HOLY SHIT THIS CAUSED ISSUES FOR HOURS)
  outputs[0, :] = 0
  outputs[-1, :] = 0
  outputs[:, 0] = 0
  outputs[:, -1] = 0

  # Edge detection and contour finding
  outputs = cv2.threshold(outputs, 200, 255, cv2.THRESH_BINARY)[1]
  outputs = cv2.Canny(outputs, 100, 200, apertureSize=3, L2gradient=True)
  outputs = cv2.findContours((outputs), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

  outputs = [contour for contour in outputs if cv2.contourArea(contour) > 1000]

  if len(outputs) == 0:
    outputs = None
  return outputs, {"debug_data": debug_output}