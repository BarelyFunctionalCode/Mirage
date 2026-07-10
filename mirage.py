"""
Starting virtual camera device for output (While also preserving the OBS virtual camera)
sudo modprobe -r v4l2loopback
sudo modprobe v4l2loopback devices=2 exclusive_caps=1,1 video_nr=7,8 card_label="OBS Virtual Camera,Mirage"

"""

import pyfakewebcam
import cv2

from vision.vision import Vision
from invocation_handler.invocation_handler import InvocationHandler

from invocation_handler.invocations.base.shape import Shape
from invocation_handler.invocations.tracker_ball import TrackerBall


# v4l2_device = '/dev/video8' # Adjust as needed
# self.output_cam = pyfakewebcam.FakeWebcam(v4l2_device, 640, 480)

# Initialize systems
vision = Vision()
invocation_handler = InvocationHandler()

# Add some test objects
invocation_handler.add_invocation(TrackerBall(position=(300, 200, 900), size=(30), color=(0, 0, 255), name='HandTracker'))
# invocation_handler.add(Shape(shape="rectangle", position=(300, 200, 900), size=(100, 100), color=(0, 255, 0)))
# invocation_handler.add(Shape(shape="rectangle", position=(300, 200, 900), size=(100, 100), color=(255, 0, 0)))

# Main loop
is_running = True
while is_running:
  is_running = vision.get_keyboard_input()
  current_frame = vision.get_current_frame()

  if current_frame is not None:
    final_render = current_frame
    final_render = invocation_handler.render(final_render, vision.data['depth'], vision.data['scene_metadata'])
    cv2.imshow('View', final_render)
    # self.output_cam.schedule_frame(final_render)
invocation_handler.stop()