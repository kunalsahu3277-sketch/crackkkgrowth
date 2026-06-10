import numpy as np
import lap

def linear_assignment(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches = [[ix, mx] for ix, mx in enumerate(x) if mx >= 0]
    return np.asarray(matches), np.where(x < 0)[0], np.where(y < 0)[0]

def ious(atlbrs, btlbrs):
    ious = np.zeros((len(atlbrs), len(btlbrs)), dtype=float)
    if ious.size == 0: return ious
    for i, a in enumerate(atlbrs):
        for j, b in enumerate(btlbrs):
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw > 0 and ih > 0:
                ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - iw*ih
                ious[i, j] = (iw * ih) / ua
    return ious

def iou_distance(atracks, btracks):
    atlbrs = atracks if len(atracks)>0 and isinstance(atracks[0], np.ndarray) else [track.tlbr for track in atracks]
    btlbrs = btracks if len(btracks)>0 and isinstance(btracks[0], np.ndarray) else [track.tlbr for track in btracks]
    return 1.0 - ious(atlbrs, btlbrs)