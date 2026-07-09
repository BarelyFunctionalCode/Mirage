#!/usr/bin/env python
import multiprocessing
import threading
import time
import freenect
import cv2
import numpy as np

from vision.preprocessing import process_color_data, process_depth_data
from vision.postprocessing.postprocessing import run_postprocessing_stack


class Vision:
  def __init__(self):
    self.debug = True

    # Create display window
    cv2.namedWindow('View')
    cv2.setMouseCallback('View', self.mouse_callback)

    # Initialize Kinect device
    self.ctx = freenect.init()
    if not self.ctx:
      freenect.error_open_device()
      return

    self.device = freenect.open_device(self.ctx, 0)
    if not self.device:
      freenect.error_open_device()
      return
  
    freenect.set_depth_mode(self.device, freenect.RESOLUTION_MEDIUM, freenect.DEPTH_REGISTERED)
    freenect.set_video_mode(self.device, freenect.RESOLUTION_MEDIUM, freenect.VIDEO_RGB)

    # Running State
    self.keep_running = True
    self.is_paused = False

    # Visualization Flags
    self.visual_flags = {
      'show_hand_outlines': True,
      'show_static_mask': False,
      'overlay_depth': False,
    }

    # Feature Flags
    self.feature_flags = {
      'contours': True,
      'hand_detection': True,
      'guestures': True,
      'static_mask': False,
      'colorized_depth': self.visual_flags['overlay_depth'],
    }

    # Data Storage
    self.data = {
      'color': None,
      'depth': None,
    }
    self.screen_rotation = 0

    self.metadata_text = ""
    self.metadata_canvas = np.full((37, 640, 3), (255, 255, 255), dtype=np.uint8)

    self.updated_frame = False
    self.current_frame = None

    # Data queues for camera capture (using multiprocessing.Queue for cross-process communication)
    self.color_queue = multiprocessing.Queue(maxsize=2)  # Small buffer to keep latest data
    self.depth_queue = multiprocessing.Queue(maxsize=2)
    
    # Start the main loop in a different thread
    self.updated_color_data = False
    self.updated_depth_data = False
    self.camera_capture_process = multiprocessing.Process(target=self.camera_capture)
    self.camera_capture_process.start()
    
    # Start queue consumer thread
    self.queue_consumer_thread = threading.Thread(target=self.queue_consumer)
    self.queue_consumer_thread.start()

  # Sets up the Kinect data callbacks and starts the data acquisition loop
  def camera_capture(self):
    def set_color_data(_dev, data, _timestamp):
      if self.is_paused: return
      try:
        # Put raw data in queue, drop oldest if queue is full
        if self.color_queue.full():
          try:
            self.color_queue.get_nowait()  # Remove oldest item
          except:
            pass
        self.color_queue.put(data, block=False)
      except:
        pass  # Drop frame if queue is still full

    def set_depth_data(_dev, data, _timestamp):
      if self.is_paused: return
      try:
        # Put raw data in queue, drop oldest if queue is full
        if self.depth_queue.full():
          try:
            self.depth_queue.get_nowait()  # Remove oldest item
          except:
            pass
        self.depth_queue.put(data, block=False)
      except:
        pass  # Drop frame if queue is still full

    freenect.runloop(depth=set_depth_data, video=set_color_data, dev=self.device)

  # Queue consumer that processes raw data and updates Vision class properties
  def queue_consumer(self):
    while self.keep_running:
      try:
        # Process color data if available
        try:
          raw_color_data = self.color_queue.get(timeout=0.001)
          processed_color_data = process_color_data(raw_color_data)
          self.data['color'] = processed_color_data
          self.updated_color_data = True
        except:
          pass
        
        # Process depth data if available
        try:
          raw_depth_data = self.depth_queue.get(timeout=0.001)

          processed_depth_data,\
          presmoothed_depth_data,\
          invalid_depth_data = process_depth_data(raw_depth_data, self.data['depth'])

          self.data['depth'] = processed_depth_data
          self.data['depth_presmoothed'] = presmoothed_depth_data
          self.data.get('debug', {}).setdefault('preprocessing', {})['invalid_depth_data'] = invalid_depth_data
          self.updated_depth_data = True
        except:
          pass

        if self.updated_color_data and self.updated_depth_data:
          self.updated_color_data = False
          self.updated_depth_data = False
          self.process_loop()
          
        # Small sleep to prevent busy waiting
        time.sleep(0.001)
        
      except Exception as e:
        if self.debug:
          print(f"Queue consumer error: {e}")
        continue

  # Stops the Kinect data acquisition and closes the device
  def stop(self):
    self.keep_running = False
    self.queue_consumer_thread.join()
    self.camera_capture_process.terminate()
    self.camera_capture_process.join()
    freenect.close_device(self.device)
    freenect.shutdown(self.ctx)
    cv2.destroyAllWindows()

  # Open CV Window mouse callback
  def mouse_callback(self, event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and self.data['depth'] is not None:
      depth_value = self.data['depth'][y, x]
      self.metadata_text = f"Depth at ({x}, {y}): {depth_value} mm"

  def get_keyboard_input(self):
    key = cv2.waitKey(1)
    if key == 27:
      self.is_paused = True
      self.stop()
      return False
    if key == ord('`'):
      # Toggle debug mode
      self.debug = not self.debug
    if key == ord('p'):
      # Toggle paused state
      self.is_paused = not self.is_paused
    if key == ord('h'):
      # Toggle hand outlines
      self.visual_flags['show_hand_outlines'] = not self.visual_flags['show_hand_outlines']
      self.feature_flags['hand_detection'] = self.visual_flags['show_hand_outlines']
      self.feature_flags['contours'] = self.visual_flags['show_hand_outlines']
    if key == ord('s'):
      # Toggle static mask
      self.visual_flags['static_mask'] = not self.visual_flags['static_mask']
    if key == ord('d'):
      # Toggle overlaying depth data on color data
      self.visual_flags['overlay_depth'] = not self.visual_flags['overlay_depth']
      self.feature_flags['colorized_depth'] = self.visual_flags['overlay_depth']
    return True

  # Used to output testing metadata on the top of the Open CV Window
  def update_metadata(self):
    self.metadata_canvas.fill(255)
    text = ""
    if self.is_paused:
      text += "PAUSED | "
    if self.metadata_text:
      text += self.metadata_text
    cv2.putText(self.metadata_canvas, text, (0, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    if self.debug:
      text = ""
      for feature, enabled in self.feature_flags.items():
        if enabled:
          text += f"{feature} | "
      cv2.putText(self.metadata_canvas, text, (0, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
      text = ""
      postprocessing_debug = self.data.get('debug', {}).get('postprocessing', {})
      for feature, data in postprocessing_debug.items():
        duration = data.get('time', 0)
        if feature in self.feature_flags and self.feature_flags[feature]:
          text += f"{feature}: {duration:.4f}s | "
      cv2.putText(self.metadata_canvas, text, (0, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

  def get_current_frame(self):
    if self.current_frame is not None and self.updated_frame:
      self.updated_frame = False
      return self.current_frame
    return None

  def process_loop(self):
    if not self.is_paused:
      # Run postprocessing stack for current frame
      # TODO: Figure out how to do this on the GPU for performance
      self.data = run_postprocessing_stack(self.data, self.feature_flags, self.debug)

      # Prepare visualization frame
      new_color_data = self.data['color'].copy().astype(np.uint8)
      new_color_data = cv2.cvtColor(new_color_data, cv2.COLOR_RGB2BGR)

      if self.visual_flags['overlay_depth']:
        # Overlay the colorized depth onto the color data
        depth_colored = self.data.get('colorized_depth', None)
        if depth_colored is not None:
          alpha = 0.5
          cv2.addWeighted(depth_colored, alpha, new_color_data, 1 - alpha, 0, new_color_data)
        
        if self.debug:
          # Overlay the invalid depth data mask onto the color data
          invalid_depth_data = self.data.get('debug', {}).get('preprocessing', {}).get('invalid_depth_data', None)
          if invalid_depth_data is not None:
            invalid_mask = invalid_depth_data != 0
            invalid_data = np.zeros((480, 640, 3), dtype=np.uint8)
            invalid_data[invalid_mask, 0] = invalid_depth_data[invalid_mask] * (255 // np.max(invalid_depth_data))
            invalid_data[invalid_mask, 1:] = 255
            invalid_data = cv2.cvtColor(invalid_data, cv2.COLOR_HSV2BGR)
            alpha = 0.5
            cv2.addWeighted(invalid_data, alpha, new_color_data, 1 - alpha, 0, new_color_data)
      
      if self.visual_flags['show_hand_outlines']:
        if self.debug:
          contour_debug_data = self.data.get('debug', {}).get('postprocessing', {}).get('contours', {}).get('data', {}).get('debug_data', None)
          if contour_debug_data is not None:
            # Overlay the contour depth data onto the color data
            if contour_debug_data.ndim == 2:
              contour_debug_data = cv2.cvtColor(contour_debug_data, cv2.COLOR_GRAY2BGR)
              contour_debug_data = cv2.applyColorMap(contour_debug_data, cv2.COLORMAP_JET)
            contour_debug_data = contour_debug_data.astype(np.uint8)
            contour_debug_data = cv2.resize(contour_debug_data, (640, 480))
            alpha = 0.5
            cv2.addWeighted(contour_debug_data, alpha, new_color_data, 1 - alpha, 0, new_color_data)

        contours = self.data.get('contours', None)
        if contours is not None:
          for i in range(len(contours)):
            color_hsv = [int(i * 180 / len(contours)), 255, 255]
            color_bgr = cv2.cvtColor(np.uint8([[color_hsv]]), cv2.COLOR_HSV2BGR)[0][0].tolist()
            # area = cv2.contourArea(contours[i])
            # moments = cv2.moments(contours[i])
            # if moments['m00'] != 0:
            #   position = (int(moments['m10'] / moments['m00']), int(moments['m01'] / moments['m00']))
            #   cv2.putText(new_color_data, f"Area: {area}", (position[0], position[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 1)
            contour = contours[i]
            # epsilon = 0.005*cv2.arcLength(contour, True)
            # contour = cv2.approxPolyDP(contour, epsilon, True)
            cv2.drawContours(new_color_data, [contour], -1, color_bgr, 1)

        # Apply the green hand outlines onto the new_color_data
        hand_detection = self.data.get('hand_detection', None)
        if hand_detection is not None:
          hand_outlines = np.zeros((480, 640, 3), dtype=np.uint8)
          for hand in hand_detection:
            if hand is not None and hand['valid']:
              position = hand['position']
              direction = hand['hand_direction']
              fingers = hand['fingers']
              area = hand['area']
              depth = hand['depth']
              valid_frames = hand['valid_frames']
              for start, end, far, length, start_end_distance in hand['finger_defects']:
                cv2.circle(hand_outlines, start, 5, (255, 0, 0), -1)
                cv2.circle(hand_outlines, end, 5, (0, 255, 0), -1)
                cv2.circle(hand_outlines, far, 5, (0, 0, 255), -1)
                cv2.putText(hand_outlines, str(int(length)), (far[0], far[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.putText(hand_outlines, str(int(start_end_distance)), (far[0], far[1] + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
              cv2.circle(hand_outlines, position, 5, (255, 255, 0), -1)
              cv2.line(hand_outlines, position, (int(position[0] + direction[0] * 50), int(position[1] + direction[1] * 50)), (255, 255, 0), 2)
              cv2.putText(hand_outlines, f"Area: {area}", (position[0], position[1] - 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
              cv2.putText(hand_outlines, f"Depth: {depth}", (position[0], position[1] - 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
              cv2.putText(hand_outlines, f"Fingers: {fingers}", (position[0], position[1] - 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
              cv2.putText(hand_outlines, f"Valid Frames: {valid_frames}", (position[0], position[1] - 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
          # cv2.drawContours(hand_outlines, [hand['contour'] for hand in hand_detection], -1, (0, 255, 0), 1)
          outline_mask = np.any(hand_outlines != [0, 0, 0], axis=-1)
          new_color_data[outline_mask] = hand_outlines[outline_mask]

      guestures = self.data.get('guestures', None)
      if guestures is not None and 'hand_rotate' in guestures:
        hand_rotate = guestures['hand_rotate']
        print(f"Hand Rotate: {hand_rotate:.4f} rad")
        self.screen_rotation -= hand_rotate


      size = new_color_data.shape
      rows, cols = size[0], size[1]
      M = cv2.getRotationMatrix2D((cols/2,rows/2), np.degrees(self.screen_rotation), 1)
      new_color_data = cv2.warpAffine(new_color_data, M, (cols, rows))

      # Set final image
      self.current_frame = new_color_data
      self.updated_frame = True

    if self.current_frame is not None and self.debug:
      self.update_metadata()
      # Replace top portion of image with metadata canvas
      self.current_frame[0:self.metadata_canvas.shape[0], 0:self.metadata_canvas.shape[1]] = self.metadata_canvas