import cv2

# Corrected path — note the missing slash and correct file name
face_cap = cv2.CascadeClassifier(
    "C:/Users/zaini/AppData/Local/Programs/Python/Python313/Lib/site-packages/cv2/data/haarcascade_frontalface_default.xml"
)

# Start webcam
video_cap = cv2.VideoCapture(0)

while True:
    ret, video_data = video_cap.read()
    if not ret:
        break

    # Convert to grayscale
    col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cap.detectMultiScale(
        col,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # Draw rectangle around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(video_data, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Show live video
    cv2.imshow("video_live", video_data)

    # Press 'a' to exit
    if cv2.waitKey(10) & 0xFF == ord('a'):
        break

video_cap.release()
cv2.destroyAllWindows()
