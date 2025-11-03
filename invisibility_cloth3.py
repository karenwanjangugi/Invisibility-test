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

def capture_cloth_color(cap):
    print("\nHold your pink cloth steady in front of the camera...")
    print("The program will capture its color in 5 seconds.")
    
    for i in range(5, 0, -1):
        print(f"Capturing in {i}...")
        ret, frame = cap.read()
        cv2.imshow("Hold Cloth", frame)
        cv2.waitKey(1000)

    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    h, w, _ = frame.shape
    # Define center sample region (20x20)
    cx, cy = w // 2, h // 2
    sample_size = 20
    roi = hsv[cy - sample_size:cy + sample_size, cx - sample_size:cx + sample_size]

    avg_color = np.mean(roi.reshape(-1, 3), axis=0)
    avg_color = np.uint8(avg_color)

    print(f"Average HSV color of cloth: {avg_color}")

    # Define range with tolerance
    lower = np.clip(avg_color - np.array([10, 40, 40]), 0, 255)
    upper = np.clip(avg_color + np.array([10, 40, 40]), 0, 255)

    print(f"Lower HSV: {lower}")
    print(f"Upper HSV: {upper}")

    cv2.destroyWindow("Hold Cloth")
    return lower, upper

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # Step 1: Capture the cloth color
    lower_hsv, upper_hsv = capture_cloth_color(cap)

    # Step 2: Capture background
    bg = get_background(cap, n_frames=80)
    print("\nBackground captured. Move into the frame with your pink cloth!")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

        mask_inv = cv2.bitwise_not(mask)
        fg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        bg_part = cv2.bitwise_and(bg, bg, mask=mask)

        final = cv2.addWeighted(fg, 1, bg_part, 1, 0)

        cv2.imshow("Invisibility Cloak (Auto Pink Detection)", final)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
