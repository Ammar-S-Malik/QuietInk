import numpy as np
from scipy.ndimage import distance_transform_edt

from quietink.margins import margins


def test_thin_labels_vanish_with_distance_and_far_blobs_do_not():
    ink, sup = np.zeros((200, 200), bool), np.ones((200, 200), bool)
    ink[90:110, 20:180] = True
    distance = distance_transform_edt(~ink)
    halo = np.where(distance <= 6, 0.9, 0.1)                 # the model draws the same stroke, only thicker
    blob = np.where(ink, 0.9, 0.1)
    blob[10:40, 10:40] = 0.9                                 # a mark far from any label
    a, b = (margins(p, ink, sup, distance, gaps=(0, 8)) for p in (halo, blob))
    assert a["false_ink"][0] > 0.05 and a["false_ink"][1] == 0
    assert b["false_ink"][1] > b["false_ink"][0] > 0
