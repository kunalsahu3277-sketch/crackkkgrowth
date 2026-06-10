from yolox.tracker.byte_tracker import BYTETracker

class Args:
    track_thresh = 0.25
    track_buffer = 30
    match_thresh = 0.8
    mot20 = False

tracker = BYTETracker(Args(), frame_rate=30)

print("Tracker Created Successfully")