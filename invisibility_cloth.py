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

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # Step 1: Capture background
    bg = get_background(cap, n_frames=80)
    print("Background captured. Move into the frame with your yellow cloth!")

    # Step 2: Start invisibility effect
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # -----------------------------
        # Yellow color range in HSV
        # -----------------------------
        # You can tweak these if your cloth lighting changes
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([35, 255, 255])

        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # Refine mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

        # Invert mask for non-yellow regions
        mask_inv = cv2.bitwise_not(mask)

        # Extract parts of image
        fg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        bg_part = cv2.bitwise_and(bg, bg, mask=mask)

        # Combine both
        final = cv2.addWeighted(fg, 1, bg_part, 1, 0)

        cv2.imshow("Invisibility Cloak (Yellow)", final)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
