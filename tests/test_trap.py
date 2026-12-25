import numpy as np

from quietink import trap


def test_each_pixel_gets_the_colour_of_its_case():
    prob = np.array([[0.9, 0.1, 0.9, 0.1, 0.9]])
    ink = np.array([[True, True, False, False, True]])
    sup = np.array([[True, True, True, True, False]])
    got = [tuple(int(v) for v in c) for c in trap.marked(prob, ink, sup, 0.5)[0]]
    assert got == [trap.FOUND, trap.MISSED, trap.FALSE, trap.BLANK, trap.UNLABELLED]
