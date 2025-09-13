import cv2
import mediapipe as mp
import pyautogui
import math
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Get screen size
screen_w, screen_h = pyautogui.size()

# Start webcam
cap = cv2.VideoCapture(0)

# Debounce click
last_click_time = 0
click_delay = 0.3  # seconds

# Drag state
dragging = False
prev_scroll_y = None

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = hand_landmarks.landmark
            h, w, _ = img.shape

            # Finger tips
            ix, iy = int(lm_list[8].x * w), int(lm_list[8].y * h)   # Index
            mx, my = int(lm_list[12].x * w), int(lm_list[12].y * h) # Middle
            tx, ty = int(lm_list[4].x * w), int(lm_list[4].y * h)   # Thumb

            # Map index to screen for cursor
            screen_x = screen_w * lm_list[8].x
            screen_y = screen_h * lm_list[8].y
            pyautogui.moveTo(screen_x, screen_y)

            # Draw
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.circle(img, (ix, iy), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (mx, my), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (tx, ty), 10, (255, 0, 255), cv2.FILLED)

            # Distances
            dist_index_thumb = math.hypot(tx - ix, ty - iy)
            dist_middle_thumb = math.hypot(tx - mx, ty - my)
            dist_index_middle = math.hypot(ix - mx, iy - my)

            # ----- LEFT CLICK -----
            if dist_index_thumb < 40:
                if not dragging and time.time() - last_click_time > click_delay:
                    pyautogui.click()
                    last_click_time = time.time()
                    cv2.circle(img, (ix, iy), 15, (0, 255, 0), cv2.FILLED)

            # ----- RIGHT CLICK -----
            if dist_middle_thumb < 40:
                if time.time() - last_click_time > click_delay:
                    pyautogui.click(button='right')
                    last_click_time = time.time()
                    cv2.circle(img, (mx, my), 15, (0, 0, 255), cv2.FILLED)

            # ----- DRAG & DROP -----
            if dist_index_thumb < 30:  # Pinch detected
                if not dragging:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

            # ----- SCROLLING -----
            if dist_index_middle < 40:  # Fingers close together
                if prev_scroll_y is not None:
                    diff = my - prev_scroll_y
                    if abs(diff) > 10:  # threshold for smoothness
                        if diff > 0:
                            pyautogui.scroll(-50)  # scroll down
                        else:
                            pyautogui.scroll(50)   # scroll up
                prev_scroll_y = my
            else:
                prev_scroll_y = None

    cv2.imshow("Virtual Mouse", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
