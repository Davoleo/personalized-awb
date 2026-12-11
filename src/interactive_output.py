import cv2 as cv
import numpy as np

ALPHA, BETA = 0.20, 0.15
#ALPHA, BETA = 0.25, 0.20
STEPS = 100 # trackbar resolution

CCT_COUNT = 2 * STEPS + 1      # slider positions 0..CCT_COUNT-1 span [CCT_MIN, CCT_MAX]

def user_gains(t: float, q: float, alpha: float, beta: float) -> np.ndarray:
    """RGB gain offsets based on user input, t and q are sliders centered at (0,0) which means no change"""
    r = np.exp(alpha * t + beta * q)
    g = 1.0
    b = np.exp(-alpha*t + beta * q)
    return np.array([r, g, b])

def interactive(samples):
    """
    samples: list of (label: str, base_gains: np.ndarray, frame_fn)
    render_fn(gains: np.ndarray) -> uint8 sRGB image
    Keys: a / LEFT prev sample, d / RIGHT next sample, r reset sliders, esc quit
    """
    win = "Personalized AWB"
    cv.namedWindow(win, cv.WINDOW_AUTOSIZE)
    idx = 0

    def to_param(val):
        return (val-STEPS) / STEPS

    def refresh(_=None):
        _, base_gains, render_fn = samples[idx]
        t = to_param(cv.getTrackbarPos('R/B (t)', win))
        q = to_param(cv.getTrackbarPos('R&B/G (q)', win))
        gains = base_gains * user_gains(t, q, ALPHA, BETA)
        cv.imshow(win, render_fn(gains))

    def switch(d):
        nonlocal idx
        idx = (idx + d) % len(samples)
        label = samples[idx][0]
        print(f"switching to {label}")
        cv.setWindowTitle(win, f"{win} - {label} [{idx + 1}/{len(samples)}]")
        cv.setTrackbarPos("R/B (t)", win, STEPS) # fires refresh on new sample
        cv.setTrackbarPos("R&B/G (q)", win, STEPS)
        refresh()  # make sure we refresh even if trackbar are already in initial position.

    cv.createTrackbar('R/B (t)', win, STEPS, 2*STEPS, refresh)
    cv.createTrackbar('R&B/G (q)', win, STEPS, 2*STEPS, refresh)
    refresh()

    while True:
        key = cv.waitKey(30) & 0xFF
        if key == 27: # esc: quit
            break
        if key == ord('r'):
            cv.setTrackbarPos("R/B (t)", win, STEPS)
            cv.setTrackbarPos("R&B/G (q)", win, STEPS)
        elif key in (ord('d'), 39): # d or ->
            switch(1)
        elif key in (ord('a'), 37): # a or <-
            switch(-1)

    cv.destroyAllWindows()

def interactive_cct(samples):
    """
    CCT-slider variant of interactive(): one trackbar picks the target correlated colour
    temperature; frame_fn rebuilds the illuminant from it and renders the corrected image.
    samples: list of (label: str, init_cct: float, frame_fn)
    frame_fn(cct: float) -> uint8 BGR image
    Keys: a / LEFT prev sample, d / RIGHT next sample, r reset slider to init_cct, esc quit
    """
    win = "Personalized AWB"
    cv.namedWindow(win, cv.WINDOW_AUTOSIZE)
    idx = 0

    def to_cct(pos):
        return cct_min + (cct_max - cct_min) * pos / (CCT_COUNT - 1)

    def to_pos(cct):
        return int(np.clip(round((cct - cct_min) / (cct_max - cct_min) * (CCT_COUNT - 1)), 0, CCT_COUNT - 1))

    def refresh(_=None):
        label, _init_cct, frame_fn = samples[idx]
        cct = to_cct(cv.getTrackbarPos('CCT (K)', win))
        cv.setWindowTitle(win, f"{win} - {label} [{idx + 1}/{len(samples)}] @ {round(cct)} K")
        cv.imshow(win, frame_fn(cct))

    def switch(d):
        nonlocal idx
        idx = (idx + d) % len(samples)
        label, init_cct, _ = samples[idx]

        nonlocal cct_min
        nonlocal cct_max
        cct_min = init_cct - 1000
        cct_max = init_cct + 1000
        print(f"switching to {label}")
        cv.setTrackbarPos("CCT (K)", win, to_pos(init_cct)) # fires refresh on new sample
        refresh()  # make sure we refresh even if trackbar is already in initial position.

    cct0 = samples[0][1]
    cct_min, cct_max = cct0-1000, cct0+1000
    cv.createTrackbar('CCT (K)', win, to_pos(cct0), CCT_COUNT, refresh)
    refresh()

    while True:
        key = cv.waitKey(30) & 0xFF
        if key == 27: # esc: quit
            break
        if key == ord('r'):
            cv.setTrackbarPos("CCT (K)", win, to_pos(samples[idx][1]))
        elif key in (ord('d'), 39): # d or ->
            switch(1)
        elif key in (ord('a'), 37): # a or <-
            switch(-1)

    cv.destroyAllWindows()