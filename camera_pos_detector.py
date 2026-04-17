# import os
# os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
from typing import Tuple


SAMPLE_IMGSZ = (640, 640)


def generate_marker(): 
    # Define the dictionary we want to use
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)

    # Generate a marker
    marker_id = 0
    marker_size = 200  # Size in pixels
    marker_image = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)
    cv2.imwrite('tag16h5(2).png', marker_image)


def show_image(image): 
    cv2.imshow("image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def draw_bounding_box_and_camera_position(image, corners, ids, camera_position, units="cm"): 
    if ids is None: 
        return
    
    for pts in corners[0]: 
        int_pts = np.array(pts, dtype=np.int32)
        image = cv2.line(image, int_pts[0], int_pts[1], (0, 0, 255), 4)
        image = cv2.line(image, int_pts[1], int_pts[2], (0, 0, 255), 4)
        image = cv2.line(image, int_pts[2], int_pts[3], (0, 0, 255), 4)
        image = cv2.line(image, int_pts[3], int_pts[0], (0, 0, 255), 4)

    cv2.aruco.drawDetectedMarkers(image, corners, ids, borderColor=(0, 0, 255))
    cv2.putText(
        image, 
        str(f"camera position: ({camera_position[0][0]:.2f}, {camera_position[1][0]:.2f}, {camera_position[2][0]:.2f}) {units}"), 
        (20, 20), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.7, 
        (0, 0, 255), 
        2
    )

    
    


def detect_april_tag(image): 
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
    params = cv2.aruco.DetectorParameters()

    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected =  detector.detectMarkers(gray)

    return corners, ids, rejected


def get_projection_parameters(corners, img_sz: Tuple[int, int], img_focus = None, marker_size = 3): 
    imagePoints = np.array(corners[0][0])
    half = marker_size / 2

    objectPoints = np.array([
        [-half,  half, 0 ],
        [ half,  half, 0 ],
        [ half, -half, 0 ],
        [-half, -half, 0 ]
    ])

    width, height = img_sz

    focal_length = width if img_focus is None else img_focus              

    cameraMatrix = np.array([
        [focal_length,      0,       height / 2],
        [     0,       focal_length, width / 2],
        [     0,            0,            1    ]
    ], dtype=np.float32)

    distCoeffs = np.zeros((4, 1))     

    return imagePoints, objectPoints, cameraMatrix, distCoeffs
    

def get_object_pos(corners, img_sz: Tuple[int, int], img_focus = None, marker_size = 3): 


    imagePoints, objectPoints, cameraMatrix, distCoeffs = get_projection_parameters(corners, img_sz, img_focus, marker_size)
    retval, rvec, tvec = cv2.solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs)

    if not retval: 
        print("Pose estimation failed")
        return None, None

    return rvec, tvec

    
def get_error(rvec, tvec, corners, img_sz: Tuple[int, int], img_focus = None, marker_size = 3): 

    imagePoints, objectPoints, cameraMatrix, distCoeffs = get_projection_parameters(corners, img_sz, img_focus, marker_size)
    projected_points, _ = cv2.projectPoints(
        objectPoints, rvec, tvec, cameraMatrix, distCoeffs
    )


    projected_points = projected_points.reshape((4, 2)).astype(np.float32)

    print("Actual".ljust(20), "|", "Predicted")
    for i in range(4): 
        print(f"{imagePoints[i]}".ljust(20), "|", f"{projected_points[i]}")


    # Compute reprojection error
    error = cv2.norm(imagePoints, projected_points, cv2.NORM_L2)
    reprojection_error = error / len(objectPoints)

    print(f"Reprojection error: {reprojection_error:.4f} px")

    
def where_am_i(tvec, rvec, units="cm"): 
    R, _ = cv2.Rodrigues(rvec)
    camera_position = -R.T @ tvec
    print(f"I am {camera_position[0][0]:.2f} {units} on x-axis, I am {camera_position[1][0]:.2f} {units} on y-axis, and I am {camera_position[2][0]:.2f} {units} on z-axis from the given april tag")
    return camera_position



if __name__ == "__main__": 
    image = cv2.resize(cv2.imread("3.jpeg"), SAMPLE_IMGSZ)
    corners, ids, rejected = detect_april_tag(image)



    rvec, tvec = get_object_pos(corners, SAMPLE_IMGSZ, None, 3)


    print(f"rvec: \n{rvec}")
    print(f"tvec: \n{tvec}")

    get_error(rvec, tvec, corners, SAMPLE_IMGSZ, None, 3) 
    
    camera_position = where_am_i(tvec, rvec)

    draw_bounding_box_and_camera_position(image, corners, ids, camera_position)
    show_image(image)
    






