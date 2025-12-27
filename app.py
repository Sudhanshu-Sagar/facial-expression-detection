import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

# Cache model loading
@st.cache_resource
def load_models():
    face_model = YOLO("/Users/sai/Downloads/Facial Expression/Output/face_detection.pt")  # YOLO Face Detection Model
    expression_model = load_model("expression_model.keras")  # CNN Expression Model
    return face_model, expression_model

# Load models
face_model, expression_model = load_models()

# Expression Labels
EXPRESSIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5, min_detection_confidence=0.5)

# Sidebar Menu
st.sidebar.title("Choose an Option")
app_mode = st.sidebar.radio("Select a Mode:", ["Face Detection", "Image Segmentation"])

# Face Detection Function
def detect_faces(image):
    """Detects faces using YOLO and returns face regions & bounding boxes."""
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    results = face_model(image_bgr)[0]
    faces = []

    for result in results.boxes.xyxy:
        x1, y1, x2, y2 = map(int, result[:4])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

        face = image[y1:y2, x1:x2]
        if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
            continue

        faces.append((face, (x1, y1, x2, y2)))

    return faces

# Expression Prediction Function
def predict_expressions(image, faces):
    """Predicts expressions for detected faces and draws bounding boxes."""
    image_with_boxes = image.copy()
    detected_faces = []

    for face, (x1, y1, x2, y2) in faces:
        face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (48, 48))
        face_resized = face_resized.astype("float") / 255.0
        face_resized = img_to_array(face_resized)
        face_resized = np.expand_dims(face_resized, axis=0)

        predictions = expression_model.predict(face_resized)
        expression = EXPRESSIONS[np.argmax(predictions)]

        cv2.rectangle(image_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(image_with_boxes, expression, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2, cv2.LINE_AA)

        detected_faces.append((face, expression, (x1, y1, x2, y2)))

    return image_with_boxes, detected_faces

# Face Segmentation Function
def segment_faces(image, faces):
    """Applies MediaPipe Face Mesh on detected faces."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    segmented_image = image.copy()

    for face, (x1, y1, x2, y2) in faces:
        face_rgb = image_rgb[y1:y2, x1:x2]
        results = face_mesh.process(face_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                for landmark in face_landmarks.landmark:
                    fx, fy = int(landmark.x * face_rgb.shape[1]), int(landmark.y * face_rgb.shape[0])
                    global_x, global_y = x1 + fx, y1 + fy  # Map to original image
                    cv2.circle(segmented_image, (global_x, global_y), 1, (0, 255, 0), -1)

    return segmented_image

# Handle Image Input
if "captured_image" not in st.session_state:
    st.session_state.captured_image = None

def capture_image():
    """Captures an image from the webcam."""
    st.write("Live Camera Feed (Press 'Capture' to take a photo)")
    capture_button = st.button("Capture")
    cap = cv2.VideoCapture(0)
    FRAME_WINDOW = st.image([])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to open camera.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame_rgb, channels="RGB")

        if capture_button:
            st.session_state.captured_image = frame_rgb
            break

    cap.release()
    FRAME_WINDOW.empty()

# **Face Detection & Expression Recognition**
if app_mode == "Face Detection":
    st.title("Face Detection & Expression Recognition")
    st.write("Upload an image or take a photo using your webcam.")

    input_mode = st.radio("Select Input Mode:", ["Upload Image", "Take a Photo"])

    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            image = np.array(image)
            st.session_state.captured_image = image

    elif input_mode == "Take a Photo":
        capture_image()

    if st.session_state.captured_image is not None:
        faces = detect_faces(st.session_state.captured_image)
        detected_image, detected_faces = predict_expressions(st.session_state.captured_image, faces)
        st.image(detected_image, caption="Detected Faces with Expressions", use_column_width=True)

        if not detected_faces:
            st.warning("No faces detected in the image.")
        else:
            for i, (face, expression, _) in enumerate(detected_faces):
                st.image(face, caption=f"Face {i+1}: {expression}", use_column_width=True)

    if st.button("Reset"):
        st.session_state.captured_image = None

# **Image Segmentation Using YOLO Detected Faces**
elif app_mode == "Image Segmentation":
    st.title("Face Segmentation Using YOLO + MediaPipe")
    st.write("Upload an image or take a photo to see detailed face segmentation.")

    input_mode = st.radio("Select Input Mode:", ["Upload Image", "Take a Photo"])

    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            image = np.array(image)
            st.session_state.captured_image = image

    elif input_mode == "Take a Photo":
        capture_image()

    if st.session_state.captured_image is not None:
        faces = detect_faces(st.session_state.captured_image)
        if faces:
            segmented_image = segment_faces(st.session_state.captured_image, faces)
            st.image(segmented_image, caption="Segmented Faces with Landmarks", use_column_width=True)
        else:
            st.warning("No faces detected in the image.")

    if st.button("Reset"):
        st.session_state.captured_image = None