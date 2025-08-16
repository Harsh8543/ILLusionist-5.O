import cv2
import numpy as np
from collections import deque

# ------------------------------
# Utility: Trackbars for HSV
# ------------------------------
def nothing(x): pass

def create_hsv_trackbars(win):
    cv2.createTrackbar("H_low",  win, 0,   179, nothing)
    cv2.createTrackbar("S_low",  win, 120, 255, nothing)
    cv2.createTrackbar("V_low",  win, 70,  255, nothing)
    cv2.createTrackbar("H_high", win, 10,  179, nothing)
    cv2.createTrackbar("S_high", win, 255, 255, nothing)
    cv2.createTrackbar("V_high", win, 255, 255, nothing)
    cv2.createTrackbar("H2_low", win, 170, 179, nothing)
    cv2.createTrackbar("H2_high",win, 179, 179, nothing)

def get_hsv_ranges_from_trackbars(win):
    hl  = cv2.getTrackbarPos("H_low",  win)
    sl  = cv2.getTrackbarPos("S_low",  win)
    vl  = cv2.getTrackbarPos("V_low",  win)
    hh  = cv2.getTrackbarPos("H_high", win)
    sh  = cv2.getTrackbarPos("S_high", win)
    vh  = cv2.getTrackbarPos("V_high", win)
    h2l = cv2.getTrackbarPos("H2_low", win)
    h2h = cv2.getTrackbarPos("H2_high",win)
    lower1 = np.array([hl,  sl,  vl])
    upper1 = np.array([hh,  sh,  vh])
    lower2 = np.array([h2l, sl,  vl])
    upper2 = np.array([h2h, sh,  vh])
    return lower1, upper1, lower2, upper2

# Default RED
DEF_L1 = np.array([0, 120, 70]);   DEF_U1 = np.array([10, 255, 255])
DEF_L2 = np.array([170,120, 70]);  DEF_U2 = np.array([179,255, 255])

# ------------------------------
# Utility: Skin (hand) mask (YCrCb simple range)
# ------------------------------
def skin_mask_bgr(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    mask = cv2.medianBlur(mask, 7)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8), 2)
    return mask

# ------------------------------
# Utility: Mask cleanup
# ------------------------------
K_OPEN  = np.ones((3,3), np.uint8)
K_CLOSE = np.ones((7,7), np.uint8)

def clean_mask(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K_OPEN, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K_CLOSE, iterations=2)
    mask = cv2.GaussianBlur(mask, (7,7), 0)
    return mask

# ------------------------------
# Main App
# ------------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: camera not accessible.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ctrl_win = "HSV Controls (t=toggle)"
    cv2.namedWindow(ctrl_win)
    create_hsv_trackbars(ctrl_win)
    use_trackbars = False

    background = None
    mode = 1
    erase_memory = None
    hand_triggered_once = False
    clones = []
    reverse_buffer = deque(maxlen=120)

    print("""
Keys:
  b = capture background (stand out of frame)
  1 = Invisibility Cloak
  2 = Disappearing Object
  3 = Clone Yourself (a=add, r=reset)
  4 = Reverse Motion
  5 = Floating Object
  t = Toggle HSV trackbars
  q = Quit
""")

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if use_trackbars:
            L1,U1,L2,U2 = get_hsv_ranges_from_trackbars(ctrl_win)
        else:
            L1,U1,L2,U2 = DEF_L1,DEF_U1,DEF_L2,DEF_U2

        mask1 = cv2.inRange(hsv, L1, U1)
        mask2 = cv2.inRange(hsv, L2, U2)
        color_mask = clean_mask(cv2.bitwise_or(mask1, mask2))

        reverse_buffer.append(frame.copy())
        out = frame.copy()

        # ------------ Modes ------------
        if mode == 1 and background is not None:
            inv = cv2.bitwise_not(color_mask)
            fg = cv2.bitwise_and(frame, frame, mask=inv)
            bg_c = cv2.bitwise_and(background, background, mask=color_mask)
            out = cv2.addWeighted(fg, 1, bg_c, 1, 0)

        elif mode == 2 and background is not None:
            hand = skin_mask_bgr(frame)
            hand = clean_mask(hand)
            out = frame.copy()
            contours, _ = cv2.findContours(hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            big = None; big_area = 0
            for c in contours:
                area = cv2.contourArea(c)
                if area > big_area:
                    big_area = area; big = c
            if big is not None and big_area > 5000:
                x,y,w,h = cv2.boundingRect(big)
                pad = 15
                x = max(0, x-pad); y = max(0, y-pad)
                w = min(out.shape[1]-x, w+2*pad)
                h = min(out.shape[0]-y, h+2*pad)
                if erase_memory is None:
                    erase_memory = np.zeros_like(frame)
                erase_memory[y:y+h, x:x+w] = background[y:y+h, x:x+w]
                hand_triggered_once = True
            if erase_memory is not None and hand_triggered_once:
                mask_erase = cv2.cvtColor(erase_memory, cv2.COLOR_BGR2GRAY)
                _, mask_erase = cv2.threshold(mask_erase, 1, 255, cv2.THRESH_BINARY)
                inv = cv2.bitwise_not(mask_erase)
                fg = cv2.bitwise_and(out, out, mask=inv)
                bg_e = cv2.bitwise_and(erase_memory, erase_memory, mask=mask_erase)
                out = cv2.add(fg, bg_e)

        elif mode == 3 and background is not None:
            diff = cv2.absdiff(frame, background)
            diffg = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, person_mask = cv2.threshold(diffg, 35, 255, cv2.THRESH_BINARY)
            person_mask = clean_mask(person_mask)
            base = background.copy()
            for cm in clones:
                inv = cv2.bitwise_not(cm)
                bg = cv2.bitwise_and(base, base, mask=inv)
                fg = cv2.bitwise_and(frame, frame, mask=cm)
                base = cv2.add(bg, fg)
            out = base
            inv = cv2.bitwise_not(person_mask)
            bg = cv2.bitwise_and(out, out, mask=inv)
            fg = cv2.bitwise_and(frame, frame, mask=person_mask)
            out = cv2.add(bg, fg)

        elif mode == 4:
            if len(reverse_buffer) > 10:
                frames_rev = list(reverse_buffer)[::-1]
                out = frames_rev[0]
                reverse_buffer.popleft()
            else:
                out = frame.copy()

        elif mode == 5 and background is not None:
            out = frame.copy()
            contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                if cv2.contourArea(c) > 1500:
                    x,y,w,h = cv2.boundingRect(c)
                    band_h = int(h*0.6)
                    ux = max(0, x - int(0.1*w))
                    uw = min(out.shape[1]-ux, int(w*1.2))
                    uy = min(out.shape[0]-1, y + h)
                    uh = min(out.shape[0]-uy, band_h)
                    out[uy:uy+uh, ux:ux+uw] = background[uy:uy+uh, ux:ux+uw]

        # ------------ Dual View UI ------------
        # Resize both for side-by-side view
        disp_in = cv2.resize(frame, (480,360))
        disp_out = cv2.resize(out, (480,360))
        combined = np.hstack((disp_in, disp_out))

        cv2.putText(combined, "Input Feed", (40,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
        cv2.putText(combined, "Processed Output", (520,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

        cv2.imshow("Illusionist 5.0 - Dual View", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('b'):
            frames = []
            for _ in range(30):
                ok2, f2 = cap.read()
                if not ok2: break
                f2 = cv2.flip(f2, 1)
                frames.append(f2.astype(np.float32))
                cv2.waitKey(1)
            if frames:
                background = (np.mean(frames, axis=0)).astype(np.uint8)
                print("Background captured.")
        elif key in [ord('1'),ord('2'),ord('3'),ord('4'),ord('5')]:
            mode = int(chr(key))
            if mode != 3: clones.clear()
            if mode != 2: erase_memory = None; hand_triggered_once=False
        elif key == ord('t'):
            use_trackbars = not use_trackbars
        elif key == ord('a') and mode == 3 and background is not None:
            diff = cv2.absdiff(frame, background)
            diffg = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, cm = cv2.threshold(diffg, 35, 255, cv2.THRESH_BINARY)
            cm = clean_mask(cm)
            clones.append(cm)
        elif key == ord('r'):
            if mode == 3: clones.clear()
            if mode == 2: erase_memory = None; hand_triggered_once=False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
