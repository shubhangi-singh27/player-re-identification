'''from deep_sort_realtime.deep_sort.kalman_filter import KalmanFilter

class CustomKalmanFilter(KalmanFilter):
  def __init__(self):
    super().__init__()

    self._std_weight_position = 1.0 / 10
    self._std_weight_velocity = 1.0 / 80'''

from deep_sort_realtime.deepsort_tracker import DeepSort

class CustomDeepSort(DeepSort):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)     # Accessing the internal Kalman filter:
    kf = self.tracker.kf                 # Adjust position-related process noise:
    kf._std_weight_position = 1.0 / 10    # Adjust velocity-related process noise:
    kf._std_weight_velocity = 1.0 / 80


class Tracker:
  def __init__(self):
    self.object_tracker = CustomDeepSort(
        max_age=50,                 # Keeps a track alive for 50 frames
        n_init=10,                  # A new detection must appear in 10 consecutive frames for official ID.
        nms_max_overlap=0.3,        # During detection, overlaps above 30% are merged into a single box.
        max_cosine_distance=0.3,    # Visual similarity threshold for matching new detections to existing tracks.
        nn_budget=50,               # Keeps the last 50 appearance feature vectors for each track.  
        embedder="torchreid",       # Torchreid model (OSNet) for generating appearance embeddings.
        embedder_model_name="osnet_x1_0",
        half=True,                  # Enables half-precision (FP16) mode in your neural network embedder
        bgr=False,
        embedder_gpu=True,          # Loads and runs the embedding model on your GPU
        max_iou_distance=0.8        # Check how much a newly detected box overlaps with where the tracker expects the object to be.
    )

  def track(self, detections, frame):
    tracks = self.object_tracker.update_tracks(detections, frame=frame)

    tracking_ids = []
    boxes = []
    for track in tracks:
      if not track.is_confirmed():
        continue
      tracking_ids.append(track.track_id)
      ltrb = track.to_ltrb()
      boxes.append(ltrb)

    return tracking_ids, boxes