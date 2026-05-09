from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO
import cv2
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')  # Prevents GUI errors when running on a server
import matplotlib.pyplot as plt
from datetime import datetime

# --- FIXED REPORTLAB IMPORTS ---
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

app = Flask(__name__)

# --------------------- Model ----------------------
# Added 'r' for raw string to fix the backslash issue
model = YOLO(r"runs\detect\train\weights\best.pt")

CLASS_NAMES = {0: "Platelets", 1: "RBC", 2: "WBC"}

# OpenCV uses BGR (Blue, Green, Red)
COLORS = {
    "Platelets": (0, 215, 255),  # Yellow-ish in BGR
    "RBC": (69, 53, 220),        # Red in BGR
    "WBC": (255, 144, 30)        # Blue in BGR
}

# ---------------------- Paths -----------------------
OUTPUT_DIR = "static/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PROCESSED_IMAGE = os.path.join(OUTPUT_DIR, "processed.jpg")
CHART_IMAGE = os.path.join(OUTPUT_DIR, "chart.png")
PDF_REPORT = os.path.join(OUTPUT_DIR, "blood_report.pdf")

# ----------------------- Global Storage ----------------
latest_counts = {}

# -------------------- Routes --------------------------
@app.route("/")
def index():
    return render_template("index.html")

# ----------------- Prediction -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    global latest_counts

    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    img_bytes = file.read()
    np_img = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    # Inference
    results = model(img)[0]

    counts = {name: 0 for name in CLASS_NAMES.values()}
    
    # Process detections
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = CLASS_NAMES[cls_id]
        counts[class_name] += 1

        # Draw Bounding Box
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = COLORS[class_name]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        label = f"{class_name} {conf*100:.1f}%"
        cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Save processed image to static folder
    cv2.imwrite(PROCESSED_IMAGE, img)
    latest_counts = counts

    return jsonify({
        "counts": counts,
        "image": "/" + PROCESSED_IMAGE  # Return path for frontend
    })

# -------------------- CHART ---------------------
def generate_chart(counts):
    plt.figure(figsize=(6, 4))
    names = list(counts.keys())
    values = list(counts.values())
    
    # Matching colors for the chart (RGB for Matplotlib)
    plt.bar(names, values, color=['#ffd700', '#dc3545', '#1e90ff'])
    plt.title("Blood Cell Distribution Analysis")
    plt.ylabel("Cell Count")
    plt.tight_layout()
    plt.savefig(CHART_IMAGE)
    plt.close()

# ------------------ PDF ------------------
def generate_pdf():
    doc = SimpleDocTemplate(PDF_REPORT, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("🩸 AI Hematology Analysis Report", styles["Title"]))
    story.append(Spacer(1, 12))

    date_str = datetime.now().strftime("%d %b %Y | %H:%M")
    story.append(Paragraph(f"<b>Date:</b> {date_str}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Image Section
    if os.path.exists(PROCESSED_IMAGE):
        story.append(Paragraph("<b>Annotated Microscopic View:</b>", styles["Heading3"]))
        story.append(RLImage(PROCESSED_IMAGE, width=400, height=300))
        story.append(Spacer(1, 12))

    # Table Section
    table_data = [["Cell Type", "Detected Count"]]
    for k, v in latest_counts.items():
        table_data.append([k, str(v)])

    t = Table(table_data, colWidths=[150, 100])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(Paragraph("<b>Quantitative Summary:</b>", styles["Heading3"]))
    story.append(t)
    story.append(Spacer(1, 12))

    # Chart Section
    if os.path.exists(CHART_IMAGE):
        story.append(Paragraph("<b>Visual Distribution:</b>", styles["Heading3"]))
        story.append(RLImage(CHART_IMAGE, width=350, height=250))

    # Disclaimer
    story.append(Spacer(1, 20))
    disclaimer_style = styles["Normal"]
    disclaimer_style.fontSize = 8
    story.append(Paragraph("<i>Disclaimer: This is an automated AI count for research use.</i>", disclaimer_style))

    doc.build(story)

# ------------------------ Download --------------------
@app.route("/download-report")
def download_report():
    if not latest_counts:
        return "Please analyze an image first.", 400
    
    generate_chart(latest_counts)
    generate_pdf()
    return send_file(PDF_REPORT, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)