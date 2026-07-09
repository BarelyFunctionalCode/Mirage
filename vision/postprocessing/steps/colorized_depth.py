import numpy as np
import cv2

input_keys = ['depth']
def process(inputs):
  inputs = {key: inputs[key] for key in input_keys if key in inputs and inputs[key] is not None}
  if len(inputs) != len(input_keys):
    return None, None
  
  
  outputs = None

  depth_normalized = cv2.normalize(inputs['depth'], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
  outputs = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
  return outputs, None