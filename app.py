import cv2
import streamlit as st
import numpy as np
from ultralytics import YOLO

st.set_page_config(page_title="Smart Surveillance System", page_icon="📹", layout="wide")

st.title("📹 Smart Surveillance System")
st.write("Real-time object detection for surveillance purposes using YOLOv8. Upload an image or video frame to detect specific objects (e.g., packages, vehicles, people).")

@st.cache_resource
def load_model():
    # Load YOLOv8 nano model for fast, lightweight inference
    model = YOLO('yolov8n.pt')
    return model

with st.spinner("Loading YOLO model..."):
    model = load_model()

# Sidebar for settings
st.sidebar.header("Detection Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

# Target classes mapping (COCO dataset)
# 0: person, 24: backpack, 26: handbag, 28: suitcase (as proxies for 'packages')
# 39: bottle, 43: knife (proxy for 'weapons')
available_targets = {
    'Person': 0,
    'Backpack / Package': 24,
    'Handbag': 26,
    'Suitcase': 28,
    'Knife / Weapon': 43
}

selected_targets_names = st.sidebar.multiselect("Select Target Objects to Detect", list(available_targets.keys()), default=['Person', 'Backpack / Package'])
selected_classes = [available_targets[name] for name in selected_targets_names]

uploaded_file = st.file_uploader("Upload Image or Video Frame", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Feed")
        st.image(img_rgb, use_column_width=True)
        
    if st.button("Run Surveillance Scan"):
        with st.spinner("Analyzing frame..."):
            # Run inference
            results = model(img_rgb, conf=confidence_threshold)
            
            # Filter results based on selected classes
            result = results[0]
            boxes = result.boxes
            
            detected_items_count = 0
            
            # Draw custom bounding boxes for filtered classes
            annotated_img = img_rgb.copy()
            
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id in selected_classes:
                    detected_items_count += 1
                    
                    # Extract coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    class_name = result.names[cls_id]
                    
                    # Draw Rectangle
                    cv2.rectangle(annotated_img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 3)
                    
                    # Draw Label
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(annotated_img, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            
            with col2:
                st.subheader("Surveillance Output")
                st.image(annotated_img, use_column_width=True)
                
            if detected_items_count > 0:
                st.error(f"🚨 ALERT: Detected {detected_items_count} target object(s) in the frame!")
            else:
                st.success("✅ Clear: No target objects detected.")

st.markdown("---")
st.markdown("*Powered by Ultralytics YOLOv8 & Streamlit*")
