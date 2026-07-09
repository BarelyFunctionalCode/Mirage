import multiprocessing
import threading
import time

from invocation_handler.object import Object

class InvocationHandler:
  def __init__(self):
    self.keep_running = True

    self.objects = []
    self.object_update_queue = multiprocessing.Queue()
    self.new_object_queue = multiprocessing.Queue()
    self.object_update_process = multiprocessing.Process(target=self.update)
    self.object_update_process.start()

    # Start queue consumer thread
    self.queue_consumer_thread = threading.Thread(target=self.queue_consumer)
    self.queue_consumer_thread.start()

  def update(self):
    while True:
      # Check for new objects to add
      while not self.new_object_queue.empty():
        obj = self.new_object_queue.get()
        self.objects.append(obj)

      for i, obj in enumerate(self.objects):
        # Test orbitting
        # TODO: Move this somewhere else
        obj.orbit_around(angle_degrees=30, radius=300, rotation_offset=i*20)
        obj.update()
      self.object_update_queue.put(self.objects)
      time.sleep(0.01)

  def queue_consumer(self):
    while self.keep_running:
      try:
        updated_objects = self.object_update_queue.get(timeout=0.1)
        if not updated_objects:
          continue
        # Order objects by depth in descending order
        updated_objects.sort(key=lambda obj: obj.position[2], reverse=True)
        self.objects = updated_objects

        time.sleep(0.001)
      except:
        pass

  def stop(self):
    self.keep_running = False
    self.queue_consumer_thread.join()
    self.object_update_process.terminate()
    self.object_update_process.join()

  def add(self, position, size, color):
    obj = Object(position, size, color)
    self.new_object_queue.put(obj)
  
  def render(self, color_data, depth_data):
    final_render = color_data
    # TODO: Figure out how to do this on the GPU for performance
    for obj in self.objects:
      final_render = obj.render(final_render, depth_data)
    return final_render