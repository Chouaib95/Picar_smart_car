from picar import front_wheels, back_wheels
from picar.SunFounder_PCA9685 import Servo
import picar
from time import sleep
import cv2
import numpy as np
import os

picar.setup()
show_image_enable   = False
draw_circle_enable  = False
scan_enable         = False
rear_wheels_enable  = True
front_wheels_enable = True
pan_tilt_enable     = True

if (show_image_enable or draw_circle_enable) and "DISPLAY" not in os.environ:
    print('Warning: Display not found, disabling display options.')
    show_image_enable   = False
    draw_circle_enable  = False

kernel = np.ones((5,5), np.uint8)
img = cv2.VideoCapture(-1)

if not img.isOpened:
    print("Camera not open")
else:
    print("Camera open")

SCREEN_WIDTH = 160
SCREEN_HIGHT = 120
img.set(3, SCREEN_WIDTH)
img.set(4, SCREEN_HIGHT)
CENTER_X = SCREEN_WIDTH / 2
CENTER_Y = SCREEN_HIGHT / 2
BALL_SIZE_MIN = SCREEN_HIGHT / 10
BALL_SIZE_MAX = SCREEN_HIGHT / 3

follow_mode = 1
CAMERA_STEP = 2
CAMERA_X_ANGLE = 20
CAMERA_Y_ANGLE = 20
MIDDLE_TOLERANT = 5
PAN_ANGLE_MAX   = 170
PAN_ANGLE_MIN   = 10
TILT_ANGLE_MAX  = 150
TILT_ANGLE_MIN  = 70
FW_ANGLE_MAX    = 90 + 30
FW_ANGLE_MIN    = 90 - 30

SCAN_POS = [[20, TILT_ANGLE_MIN], [50, TILT_ANGLE_MIN], [90, TILT_ANGLE_MIN], [130, TILT_ANGLE_MIN], [160, TILT_ANGLE_MIN], 
            [160, 80], [130, 80], [90, 80], [50, 80], [20, 80]]

bw = back_wheels.Back_Wheels()
fw = front_wheels.Front_Wheels()
pan_servo = Servo.Servo(1)
tilt_servo = Servo.Servo(2)
picar.setup()

fw.offset = 0
pan_servo.offset = 10
tilt_servo.offset = 0
bw.speed = 0
fw.turn(90)
pan_servo.write(90)
tilt_servo.write(90)

motor_speed = 60

def nothing(x):
    pass

def main():
    pan_angle = 90
    tilt_angle = 90
    fw_angle = 90
    scan_count = 0

    print("Begin!")
    while True:
        x, y, r = 0, 0, 0

        for _ in range(10):
            (tmp_x, tmp_y), tmp_r = find_blob()
            if tmp_r > BALL_SIZE_MIN:
                x, y, r = tmp_x, tmp_y, tmp_r
                break

        print(x, y, r)

        if r < BALL_SIZE_MIN:
            bw.stop()
            if scan_enable:
                pan_angle, tilt_angle = SCAN_POS[scan_count]
                if pan_tilt_enable:
                    pan_servo.write(pan_angle)
                    tilt_servo.write(tilt_angle)
                scan_count = (scan_count + 1) % len(SCAN_POS)
            else:
                sleep(0.1)
        
        elif r < BALL_SIZE_MAX:
            if follow_mode == 0:
                if abs(x - CENTER_X) > MIDDLE_TOLERANT:
                    pan_angle += CAMERA_STEP if x < CENTER_X else -CAMERA_STEP
                if abs(y - CENTER_Y) > MIDDLE_TOLERANT:
                    tilt_angle += CAMERA_STEP if y < CENTER_Y else -CAMERA_STEP
            else:
                delta_x = CENTER_X - x
                delta_y = CENTER_Y - y
                pan_angle += int(float(CAMERA_X_ANGLE) / SCREEN_WIDTH * delta_x)
                tilt_angle += int(float(CAMERA_Y_ANGLE) / SCREEN_HIGHT * delta_y)

            pan_angle = min(max(pan_angle, PAN_ANGLE_MIN), PAN_ANGLE_MAX)
            tilt_angle = min(max(tilt_angle, TILT_ANGLE_MIN), TILT_ANGLE_MAX)

            if pan_tilt_enable:
                pan_servo.write(pan_angle)
                tilt_servo.write(tilt_angle)

            sleep(0.01)
            fw_angle = 180 - pan_angle

            if fw_angle < FW_ANGLE_MIN or fw_angle > FW_ANGLE_MAX:
                fw_angle = ((180 - fw_angle) - 90) / 2 + 90
                if front_wheels_enable:
                    fw.turn(fw_angle)
                if rear_wheels_enable:
                    bw.speed = motor_speed
                    bw.forward()   # <-- inversion : avance quand hors plage
            else:
                if front_wheels_enable:
                    fw.turn(fw_angle)
                if rear_wheels_enable:
                    bw.speed = motor_speed
                    bw.backward()  # <-- inversion : recule quand dans la plage
        else:
            bw.stop()

def destroy():
    bw.stop()
    img.release()

def test():
    fw.turn(90)

def find_blob():
    radius = 0
    ret, bgr_image = img.read()
    if not ret:
        print("Failed to read image")
        return (0, 0), 0

    orig_image = bgr_image.copy()
    bgr_image = cv2.medianBlur(bgr_image, 3)
    hsv_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    # --- SEUIL POUR ORANGE ---
    lower_orange = (5, 100, 100)
    upper_orange = (20, 255, 255)
    mask = cv2.inRange(hsv_image, lower_orange, upper_orange)

    mask = cv2.GaussianBlur(mask, (9, 9), 2, 2)
    circles = cv2.HoughCircles(mask, cv2.HOUGH_GRADIENT, 1, 120, 100, 20, 10, 0)
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        all_r = np.array([])
        try:
            for i in circles[0, :]:
                all_r = np.append(all_r, int(round(i[2])))
            closest_ball = all_r.argmax()
            center = (int(round(circles[0][closest_ball][0])), int(round(circles[0][closest_ball][1])))
            radius = int(round(circles[0][closest_ball][2]))
            if draw_circle_enable:
                cv2.circle(orig_image, center, radius, (0, 255, 0), 5)
        except IndexError:
            pass

    if show_image_enable:
        cv2.imshow("Orange mask", mask)
        cv2.imshow("Detected orange ball", orig_image)

    k = cv2.waitKey(5) & 0xFF
    if k == 27:
        return (0, 0), 0
    if radius > 3:
        return center, radius
    else:
        return (0, 0), 0

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        destroy()
