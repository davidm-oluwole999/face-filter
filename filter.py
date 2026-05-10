import cv2
haar_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
facecascade= cv2.CascadeClassifier(haar_file)
filter= cv2.imread('OpenCV/R.png', -1)
cam= cv2.VideoCapture(0)
while True:
    ret, frame= cam.read()
    if not ret:
        break
    grey= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces= facecascade.detectMultiScale(grey, 1.3, 5)
    for (x, y, w, h) in faces:
        filterw= w
        filterh= h
        resizedfilter= cv2.resize(filter, (filterw, filterh))
        y1= y
        y2= y+h
        x1= x
        x2= x+w
        alpha1= resizedfilter[:, :, 3]/ 255
        alpha2= 1.0- alpha1
        for i in range(0, 3):
            frame[y1:y2, x1:x2, i]= (alpha1*resizedfilter[:, :, i]+ alpha2*frame[y1:y2, x1:x2, i])
    cv2.imshow('filter', frame)
    if cv2.waitKey(10) & 0xFF == 27:
        break
cam.release()
cv2.destroyAllWindows() 
