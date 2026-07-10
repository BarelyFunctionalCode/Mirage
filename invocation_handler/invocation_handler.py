import multiprocessing
import threading
import time

class InvocationHandler:
  def __init__(self):
    self.keep_running = True
    self.already_updated_objects = set()

    self.objects = []
    self.scene_metadata_update_queue = multiprocessing.Queue()
    self.object_update_queue = multiprocessing.Queue()
    self.new_object_queue = multiprocessing.Queue()
    self.object_update_process = multiprocessing.Process(target=self.update)
    self.object_update_process.start()

    # Start queue consumer thread
    self.queue_consumer_thread = threading.Thread(target=self.queue_consumer)
    self.queue_consumer_thread.start()


  def update(self):
    self.last_update_time = time.time()
    while True:
      # Check for new objects to add
      while not self.new_object_queue.empty():
        obj = self.new_object_queue.get()
        self.objects.append(obj)

      scene_metadata = None
      if not self.scene_metadata_update_queue.empty():
        scene_metadata = self.scene_metadata_update_queue.get()
        self.already_updated_objects.clear()  # Clear the set of already updated objects for the new frame
        
      if scene_metadata is not None:
        hands = scene_metadata.get('hands')
        if hands is not None:
          for hand in hands:
            # Update the tracker ball's position based on the hand's position
            tracker_ball = self.get_invocation('HandTracker')
            if tracker_ball:
              tracker_ball.update_tracker_position(hand['position'], 1000)
      
      delta_time = time.time() - self.last_update_time
      self.last_update_time = time.time()
      for obj in self.objects:
        obj.update(delta_time)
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

  def add_invocation(self, obj):
    self.new_object_queue.put(obj)

  def get_invocation(self, name):
    for obj in self.objects:
      if obj.name == name:
        return obj
    return None
  
  # def update_invocation(self, object):
  #   if self.scene_metadata_update_queue.empty():
  #     self.already_updated_objects.clear()
  #   if object.name in self.already_updated_objects:
  #     return
  #   self.already_updated_objects.add(object.name)
  #   self.scene_metadata_update_queue.put((object.name, object))
  
  def render(self, color_data, depth_data, scene_metadata):
    if scene_metadata is not None:
      self.scene_metadata_update_queue.put(scene_metadata)
    
    final_render = color_data
    # TODO: Figure out how to do this on the GPU for performance
    for obj in self.objects:
      final_render = obj.render(final_render, depth_data)
    return final_render