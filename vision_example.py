import cv2 as cv
import numpy as np
import math

vid = cv.VideoCapture('sim.mp4')
frame_no=0
#Dimensions of video frame
width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))

#Variables to resize video frame with the correct ratio
# ratio = width/height
ratio = 16/9
new_h = 1080
new_w = int(new_h*ratio) 
while True:

    
    ret, frame = vid.read()
    
    #Resize frame while maintaining ratio
    small_frame = cv.resize(frame,(new_w,new_h))

    #Convert color to HSV 
    hsv = cv.cvtColor(small_frame, cv.COLOR_BGR2HSV)

    #Convert to grayscale
    gray = cv.cvtColor(small_frame, cv.COLOR_BGR2GRAY)

    #lower and upper values of yellow in HSV coordinates
    lower_yellow = np.array([25,50,50])
    upper_yellow = np.array([35,255,255])

    #blue
    lower_blue = np.array([110,50,50])
    upper_blue = np.array([126,255,255])

    #white
    lower_white = np.array([0, 0, 150])
    upper_white = np.array([180,7,255])

    #red
    #red occupies two ranges on the hue scale of hsv: 0-15ish and 160ish - 180
    lower_red1 = np.array([0, 20, 20])
    upper_red1 = np.array([15,255,255])
    lower_red2 = np.array([160,20,20])
    upper_red2 = np.array([180, 255,255])

    #Mask the span of color in the frame. All masked pixels will be white while others are black
    mask_yellow = cv.inRange(hsv, lower_yellow, upper_yellow)
    mask_blue = cv.inRange(hsv, lower_blue, upper_blue)
    mask_white = cv.inRange(hsv, lower_white, upper_white)
    mask_red1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv.inRange(hsv, lower_red2, upper_red2)
   
    #combine red masks
    mask_red = mask_red1 + mask_red2
    #remove the masks from the white mask. the color range I used here picked up all the ranges of hue
    mask_white = mask_white - mask_yellow - mask_blue - mask_red
    
    #convex hull to wrap the areas defined with the smallest perimeter possible
    #I understand this is a fairly repetitive way to create this, and can be wrapped in a function at some point
    #find contours on each mask
    y_contours, y_hierarchy = cv.findContours(mask_yellow, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    r_contours, r_hierarchy = cv.findContours(mask_red, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    b_contours, b_hierarchy = cv.findContours(mask_blue, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE) 
    w_contours, w_hierarchy = cv.findContours(mask_white, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE) 

    # create hull array for convex hull points
    y_hull = []
    r_hull = []
    b_hull = []
    w_hull = []

    # calculate points for each contour on each mask
    for i in range(len(y_contours)):
        # creating convex hull object for each contour
        y_hull.append(cv.convexHull(y_contours[i], False))
    
    for i in range(len(r_contours)):
        # creating convex hull object for each contour
        r_hull.append(cv.convexHull(r_contours[i], False))

    for i in range(len(b_contours)):
        # creating convex hull object for each contour
        b_hull.append(cv.convexHull(b_contours[i], False))

    # for i in range(len(w_contours)):
    #     w_hull.append(cv.convexHull(w_contours[i],False))

    #define the colors to use
    yellow = (30, 255, 255)
    red = (255, 0, 0)
    blue = (0, 0, 255)
    white = (255,255, 255)

    drawing = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)

    for i in range(len(y_contours)):
        
        cv.drawContours(drawing,y_hull,i,yellow,1,8)

    for i in range(len(r_contours)):
        cv.drawContours(drawing,r_hull, i, red, 1, 8)

    for i in range(len(b_contours)):
        cv.drawContours(drawing,b_contours,i, blue,1,8)

    # for i in range(len(w_contours)):
    #     cv.drawContours(drawing, w_contours,i,white,1,8)
    print(frame_no)
    frame_no = (frame_no + 1)
    while True:
        cv.imshow('Convex Hulls',drawing)
        #cv.imshow('red mask', red_mask)
        #cv.imshow('yellow mask', yellow_mask)
        #cv.imshow('white mask', white_mask)
        #cv.imshow('blue mask', blue_mask)
        #cv.imshow('frame', frame)
    #press q to step through frames
        if cv.waitKey(1) == ord('q'):
            break        

vid.release()

cv.destroyAllWindows