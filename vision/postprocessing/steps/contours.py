import numpy as np
import cv2

input_keys = ['depth_presmoothed', 'color']
max_detection_depth = 800

def process(inputs):
  inputs = {key: inputs[key] for key in input_keys if key in inputs}
  if len(inputs) != len(input_keys):
    return None, None
  
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
  
  outputs = inputs['color'].copy()
  depth = inputs['depth_presmoothed'].copy()

  min_depth = np.min(depth[depth > 0])

  # Scale depth values from min_depth - max_detection_depth to 255-0, and set all other values to 0
  scaled_depth = np.where(
    (depth < min_depth + max_detection_depth) & (depth > 0),
    (1 - np.clip((depth - min_depth) / max_detection_depth * -3, 0.0, 1.0)) * 255,
    0
  ).astype(np.uint8)
  # scaled_depth = cv2.erode(scaled_depth, np.ones((5, 5), np.uint8), iterations=2)

  # Mix Color and depth data
  # # outputs[:, :, 1:2] = np.clip(outputs[:, :, 1:2] * (scaled_depth[:, :, np.newaxis] / 255.0), 0, 255)
  # outputs = cv2.cvtColor(outputs, cv2.COLOR_HSV2BGR)
  # outputs = cv2.cvtColor(outputs, cv2.COLOR_BGR2GRAY)
  # outputs = cv2.addWeighted(outputs, 0.5, scaled_depth, 0.5, 0)

  # # Threshold for contours
  # outputs = cv2.GaussianBlur(outputs, (5, 5), 0)
  # outputs = cv2.threshold(outputs, 100, 255, cv2.THRESH_BINARY)
  # if outputs is not None:
  #   outputs = outputs[1]

  # # Clean up noise and separate objects a little better
  # outputs = cv2.morphologyEx(outputs, cv2.MORPH_OPEN, kernel)
  # outputs = cv2.erode(outputs, kernel, iterations=1)

  max_hues = 5
  hue_range = 255 // max_hues

  outputs[scaled_depth == 0] = [0, 0, 0]
  outputs = cv2.medianBlur(outputs, 5)
  outputs = cv2.cvtColor(outputs, cv2.COLOR_BGR2HSV)
  outputs = (outputs[:, :, 0] // hue_range) * hue_range

  close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
  mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))

  unique_hues = np.unique(outputs)
  gradients = []
  for hue in unique_hues:
    if hue == 0:
      continue
    mask = (outputs == hue)
    hue_outputs = np.zeros_like(outputs, dtype=np.uint8)
    hue_outputs[mask] = hue
    hue_outputs = cv2.morphologyEx(hue_outputs, cv2.MORPH_CLOSE, close_kernel, iterations=3)
    mask = (hue_outputs == hue)
    outputs[mask] = hue_outputs[mask]
    hue_depths = np.zeros_like(depth, dtype=np.uint16)
    hue_depths[mask] = depth[mask]
    gradient = cv2.morphologyEx(hue_outputs, cv2.MORPH_GRADIENT, mask_kernel)
    gradients.append(gradient)
  
  gradient_mask = np.logical_or.reduce(gradients)
  outputs[gradient_mask] = 0

  debug_output = outputs.copy()

  









  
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