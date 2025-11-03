import cv2
import numpy as np

def get_background(cap, n_frames=60):
    print("Capturing background — please leave the frame clear...")
    bg = None
    for i in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        if bg is None:
            bg = frame.astype(np.float32)
        else:
            cv2.accumulateWeighted(frame, bg, 1.0/(i+1))
    return cv2.convertScaleAbs(bg)

def nothing(x):
    pass  # callback for trackbars

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # Step 1: Capture background
    bg = get_background(cap, n_frames=80)
    print("Background captured. Move into the frame with your pink cloth!")

    # Step 2: Create trackbars for HSV adjustment
    cv2.namedWindow("Controls")
    cv2.createTrackbar("Lower Hue", "Controls", 140, 180, nothing)
    cv2.createTrackbar("Lower Sat", "Controls", 60, 255, nothing)
    cv2.createTrackbar("Lower Val", "Controls", 100, 255, nothing)
    cv2.createTrackbar("Upper Hue", "Controls", 180, 180, nothing)
    cv2.createTrackbar("Upper Sat", "Controls", 255, 255, nothing)
    cv2.createTrackbar("Upper Val", "Controls", 255, 255, nothing)

    # Step 3: Start invisibility effect
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Get HSV values from trackbars
        lh = cv2.getTrackbarPos("Lower Hue", "Controls")
        ls = cv2.getTrackbarPos("Lower Sat", "Controls")
        lv = cv2.getTrackbarPos("Lower Val", "Controls")
        uh = cv2.getTrackbarPos("Upper Hue", "Controls")
        us = cv2.getTrackbarPos("Upper Sat", "Controls")
        uv = cv2.getTrackbarPos("Upper Val", "Controls")

        lower_pink = np.array([lh, ls, lv])
        upper_pink = np.array([uh, us, uv])

        mask = cv2.inRange(hsv, lower_pink, upper_pink)

        # Refine mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

        mask_inv = cv2.bitwise_not(mask)

        fg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        bg_part = cv2.bitwise_and(bg, bg, mask=mask)

        final = cv2.addWeighted(fg, 1, bg_part, 1, 0)

        cv2.imshow("Mask", mask)
        cv2.imshow("Invisibility Cloak (Adjustable HSV)", final)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
