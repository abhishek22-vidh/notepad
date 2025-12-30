import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Path setup
path = 'images'
attendance_path = 'attendance'

images = []
classNames = []

# Load all images from the folder
for filename in os.listdir(path):
    if filename.endswith(('.jpg', '.png', '.jpeg')):
        img = cv2.imread(f'{path}/{filename}')
        images.append(img)
        classNames.append(os.path.splitext(filename)[0])

print(f"✅ Loaded {len(images)} known faces: {classNames}")

# Encode all known faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

# Mark attendance in CSV
def markAttendance(name):
    file_path = f'{attendance_path}/attendance.csv'
    if not os.path.exists(file_path):
        with open(file_path, 'w') as f:
            f.write('Name,Date,Time\n')

    with open(file_path, 'r+') as f:
        data = f.readlines()
        nameList = [line.split(',')[0] for line in data]
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%Y-%m-%d,%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')
            print(f"🕒 Attendance marked for {name}")

encodeListKnown = findEncodings(images)
print('✅ Face encoding complete.')

# Start webcam
cap = cv2.VideoCapture(0)
print("📷 Press 'q' to exit the webcam.")

while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            markAttendance(name)

    cv2.imshow('AI Attendance', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
