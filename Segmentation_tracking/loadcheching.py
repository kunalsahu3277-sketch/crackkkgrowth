import sys

sys.path.append(
    r"C:\Users\KUNAL\Desktop\GROWTH_CRACK\ByteTrack"
)

from yolox.tracker.byte_tracker import BYTETracker

class Args:
    track_thresh = 0.15
    track_buffer = 60
    match_thresh = 0.85
    mot20 = False

tracker = BYTETracker(Args(), frame_rate=30)

print("Tracker Created Successfully")