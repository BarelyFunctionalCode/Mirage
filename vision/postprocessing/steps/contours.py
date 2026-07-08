import numpy as np
import cv2

input_keys = ['depth_presmoothed', 'color']
max_detection_depth = 800

def process(inputs):
  inputs = {key: inputs[key] for key in input_keys if key in inputs}
  if len(inputs) != len(input_keys):
    return None, None
  
  kern1d = cv2.getGaussianKernel(9, 1)
  kernel = np.outer(kern1d, kern1d)
  
  outputs = inputs['color'].copy()
  depth = inputs['depth_presmoothed'].copy()

  min_depth = np.min(depth[depth > 0])

  # Scale depth values from min_depth - max_detection_depth to 255-0, and set all other values to 0
  scaled_depth = np.where((depth < min_depth + max_detection_depth) & (depth > 0), (np.clip(np.exp((depth - min_depth) / max_detection_depth * -3), 0.0, 1.0)) * 255, 0)
  # scaled_depth = cv2.erode(scaled_depth, np.ones((5, 5), np.uint8), iterations=2)

  # Mix Color and depth data
  outputs = cv2.cvtColor(outputs, cv2.COLOR_BGR2HSV)
  # outputs[:, :, 1:2] = np.clip(outputs[:, :, 1:2] * (scaled_depth[:, :, np.newaxis] / 255.0), 0, 255)
  outputs = cv2.cvtColor(outputs, cv2.COLOR_HSV2BGR)
  outputs = cv2.cvtColor(outputs, cv2.COLOR_BGR2GRAY)
  outputs = cv2.addWeighted(outputs, 0.5, scaled_depth.astype(np.uint8), 0.5, 0)

  # Threshold for contours
  outputs = cv2.GaussianBlur(outputs, (5, 5), 0)
  debug_output = outputs.copy()
  outputs = cv2.threshold(outputs, 100, 255, cv2.THRESH_BINARY)
  if outputs is not None:
    outputs = outputs[1]

  # Clean up noise and separate objects a little better
  outputs = cv2.morphologyEx(outputs, cv2.MORPH_OPEN, kernel)
  # outputs = cv2.erode(outputs, kernel, iterations=1)
  
  # Force the edges of the image to be black, so that contours are not detected on the edges of the image (HOLY SHIT THIS CAUSED ISSUES FOR HOURS)
  outputs[0, :] = 0
  outputs[-1, :] = 0
  outputs[:, 0] = 0
  outputs[:, -1] = 0

  # Edge detection and contour finding
  outputs = cv2.Canny(outputs, 100, 200, apertureSize=3, L2gradient=True)
  outputs = cv2.findContours((outputs), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

  outputs = [contour for contour in outputs if cv2.contourArea(contour) > 1000]

  if len(outputs) == 0:
    outputs = None
  return outputs, {"debug_data": debug_output}