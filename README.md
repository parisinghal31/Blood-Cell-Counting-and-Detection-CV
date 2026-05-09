🩸 Blood Cell Detection & Counting System

A professional end-to-end Medical Computer Vision application for detecting and counting blood cells using YOLOv8, Flask, and a modern interactive dashboard UI.

>> This project performs:
- 🔍 Blood cell detection
- 🧪 RBC / WBC / Platelet classification
- 📊 Automated cell counting
- 🖼️ Visualization of predictions
- 📄 Downloadable report generation



 >> Features:

 > YOLOv8-based object detection  
 Detects:
- Red Blood Cells (RBC)
- White Blood Cells (WBC)
- Platelets

 > Interactive dashboard UI  
 > Real-time image upload & preview  
 > Dynamic prediction updates using JavaScript  
 > Annotated detection output  
 > Blood cell counting  
 > Flask backend integration  
 > Professional project structure  



>> Tech Stack:

| Technology | Purpose |
|------------|----------|
| Python | Backend + ML |
| YOLOv8 | Object Detection |
| Flask | Web Framework |
| OpenCV | Image Processing |
| HTML/CSS/JS | Frontend |
| Ultralytics | YOLO Training & Inference |



>> Project Structure

Blood-Cell-Detection/

│

├── data/

│ ├── train/

│ │ ├── images/

│ │ ├── labels/

│ │

│ ├── valid/

│ │ ├── images/

│ │ ├── labels/

│ │

│ ├── test/

│ ├── images/

│ ├── labels/

│

├── static/

│ ├── output/

|  |  ├──blood_report.pdf

|  |  ├──chart.png

|  |  ├──processed.jpg

│ ├── style.css

│ ├── script.js

│

├── templates/

│ ├── index.html

│

├── runs/

│

├── app.py

├── train.py

├── data.yaml

├── convert_labels.py

└── README.md


>> Dataset

This project uses the BCCD (Blood Cell Count and Detection) dataset from Kaggle.

> Classes:
- RBC
- WBC
- Platelets

> Dataset Link:
https://www.kaggle.com/datasets/edoardomerli/ml4cv-hands-on-1-bccd

All dataset rights belong to the original authors.



>> Detection Output:

 > The system returns:

-Bounding boxes
-Cell labels
-Detection confidence
-RBC count
-WBC count
-Platelet count



>> Example Use Cases:
-Medical diagnostics support
-Hematology analysis
-Automated blood smear examination
-AI-assisted pathology workflows