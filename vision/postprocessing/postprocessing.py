import sys
import time
import os
import importlib.util
import traceback

# For each .py file in ./steps, import the process function and add it to the features dictionary
features = {}
steps_dir = os.path.join(os.path.dirname(__file__), 'steps')
for filename in os.listdir(steps_dir):
  if filename.endswith('.py') and filename != '__init__.py':
    module_name = filename[:-3]
    file_path = os.path.join(steps_dir, filename)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    features[module_name] = {'process': module.process, 'input_keys': getattr(module, 'input_keys', [])}

def run_postprocessing_stack(data, feature_flags, debug=False):
  debug_data = {}
  try:
    for feature, enabled in feature_flags.items():
      if enabled and feature in features:
        input_keys = features[feature]['input_keys']
        if not all(key in data for key in input_keys):
          continue
        start_time = time.time()
        outputs, debug_outputs = features[feature]['process'](data)
        data[feature] = outputs
        debug_data.setdefault(feature, {"data": debug_outputs, "time": time.time() - start_time})
  except Exception as e:
    print(f"Error in postprocessing feature '{feature}': {e}")
    if debug:
      # Extract traceback info
      tb = sys.exc_info()[2]
      stack = traceback.extract_tb(tb)
      
      # Get the last frame (the error location)
      error_frame = stack[-1]
      
      print(f"Error on line {error_frame.lineno} in {error_frame.filename}")
      print(f"Code: {error_frame.line}")      

  if debug:
    data.setdefault('debug', {'postprocessing': {}})
    data['debug']['postprocessing'] = debug_data
  return data