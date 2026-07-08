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
  scaled_depth = np.where( # TODO: Maybe make exponential
    (depth < min_depth + max_detection_depth) & (depth > 0),
    (1 - np.clip((depth - min_depth) / max_detection_depth, 0.0, 1.0)) * 255,
    0
  ).astype(np.uint8)
  depth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
  scaled_depth = cv2.medianBlur(scaled_depth, 3)
  scaled_depth = cv2.morphologyEx(scaled_depth, cv2.MORPH_OPEN, depth_kernel, iterations=1)
  scaled_depth = cv2.erode(scaled_depth, depth_kernel, iterations=2)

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

  # max_hues = 5
  # hue_range = 255 // max_hues

  # outputs = cv2.cvtColor(outputs, cv2.COLOR_BGR2LAB)
  # outputs = outputs[:, :, 0] # Get the hue channel
  # outputs = cv2.medianBlur(outputs, 9)
  # outputs[scaled_depth == 0] = 0
  # outputs = cv2.threshold(outputs, 10, 255, cv2.THRESH_BINARY)[1]

  # close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
  # outputs = cv2.morphologyEx(outputs, cv2.MORPH_CLOSE, close_kernel, iterations=1)


  # mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
  # gradient = cv2.morphologyEx(outputs, cv2.MORPH_GRADIENT, mask_kernel)

  # scaled_depth[gradient > 0] = 0
  outputs = scaled_depth

  debug_output = outputs.copy()
  # outputs[outputs > 0] = ((outputs[outputs > 0] // hue_range) * hue_range + (hue_range // 2)).astype(np.uint8)

  # real_min = np.min(outputs[outputs > 0])
  # #normalize the outputs to the range of 0-255
  # outputs = np.where(outputs > 0, ((outputs - real_min) / (255 - real_min) * 255).astype(np.uint8), 0)


  

  # 
  # mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))

  # unique_hues = np.unique(outputs)
  # unique_hues.sort()
  # gradients = []
  # for hue in unique_hues:
  #   if hue == 0:
  #     continue
  #   mask = (outputs == hue)
  #   hue_outputs = np.zeros_like(outputs, dtype=np.uint8)
  #   hue_outputs[mask] = hue
  #   hue_outputs = cv2.morphologyEx(hue_outputs, cv2.MORPH_CLOSE, close_kernel, iterations=1)
  #   mask = (hue_outputs == hue)
  #   outputs[mask] = hue_outputs[mask]
  #   # hue_depths = np.zeros_like(depth, dtype=np.uint8)
  #   # hue_depths[mask] = depth[mask]
  #   gradient = cv2.morphologyEx(hue_outputs, cv2.MORPH_GRADIENT, mask_kernel)
  #   gradients.append(gradient)
  
  # gradient_mask = np.logical_or.reduce(gradients)
  # outputs[gradient_mask] = 0
  
  # outputs = np.where(gradient_mask, scaled_depth // 2, scaled_depth)

  









  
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