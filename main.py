import utils.http_session
import utils.transport
import utils.session
import cv2
from collections import deque


def faceBox(faceNet, frame):
    h, w = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 1.0, (227, 227),[104, 117, 123], swapRB=True)
    faceNet.setInput(blob)
    detections = faceNet.forward()

    boxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.7:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            boxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return frame, boxes



faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"

ageProto = "age_deploy.prototxt"
ageModel = "age_net.caffemodel"

genderProto = "gender_deploy.prototxt"
genderModel = "gender_net.caffemodel"

faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)','(25-32)', '(38-43)', '(48-53)', '(60-100)']

genderList = ['Male', 'Female']

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)


gender_buffer = deque(maxlen=15)
age_buffer = deque(maxlen=15)

frame_skip = 0

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame, boxes = faceBox(faceNet, frame)

    for box in boxes:
        x1, y1, x2, y2 = box

        face = frame[y1:y2, x1:x2]

        # ignore bad face
        if face.size == 0 or face.shape[0] < 80 or face.shape[1] < 80:
            continue

        face = cv2.resize(face, (227, 227))

        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),MODEL_MEAN_VALUES, swapRB=True)

        
        frame_skip += 1

        if frame_skip % 7 == 0:

            # GENDER
            genderNet.setInput(blob)
            gpred = genderNet.forward()
            gender_buffer.append(genderList[gpred[0].argmax()])

            # AGE
            ageNet.setInput(blob)
            apred = ageNet.forward()
            age_buffer.append(ageList[apred[0].argmax()])

        
        if len(gender_buffer) > 0:
            gender = max(set(gender_buffer), key=gender_buffer.count)
        else:
            gender = ""

        if len(age_buffer) > 0:
            age = max(set(age_buffer), key=age_buffer.count)
        else:
            age = ""

        label = f"{gender}, {age}"

        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)

    cv2.imshow("Age-Gender Stable V2", frame)

    k = cv2.waitKey(1)
    if k == ord('q'):
        break

video.release()
cv2.destroyAllWindows()