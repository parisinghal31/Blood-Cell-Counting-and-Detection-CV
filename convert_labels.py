import json
import os

# Mapping IDs from your meta.json
# 13304 (Platelets) -> 0, 13302 (RBC) -> 1, 13303 (WBC) -> 2
class_mapping = {13304: 0, 13302: 1, 13303: 2}

# Typical BCCD Image dimensions
IMG_W = 640 
IMG_H = 480

def convert_to_yolo(points):
    """Converts Supervise.ly rectangle points to YOLO format."""
    x1, y1 = points['exterior'][0]
    x2, y2 = points['exterior'][1]
    
    # Calculate normalized center coordinates, width, and height
    dw = 1. / IMG_W
    dh = 1. / IMG_H
    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0
    w = abs(x2 - x1)
    h = abs(y2 - y1)
    
    return (x_center * dw, y_center * dh, w * dw, h * dh)

def process_data():
    for split in ['train', 'valid', 'test']:
        label_path = f'data/{split}/labels'
        if not os.path.exists(label_path):
            continue
        
        print(f"Converting {split} JSON annotations...")
        
        for filename in os.listdir(label_path):
            if filename.endswith('.json'):
                full_path = os.path.join(label_path, filename)
                with open(full_path, 'r') as f:
                    data = json.load(f)
                
                # The output .txt file will have the same name as the image
                txt_filename = filename.replace('.json', '').replace('.jpeg', '') + '.txt'
                output_path = os.path.join(label_path, txt_filename)
                
                with open(output_path, 'w') as out_f:
                    for obj in data.get('objects', []):
                        class_id = class_mapping.get(obj.get('classId'))
                        if class_id is not None:
                            yolo_bbox = convert_to_yolo(obj['points'])
                            out_f.write(f"{class_id} {' '.join([f'{x:.6f}' for x in yolo_bbox])}\n")
                
                # Delete the JSON file so only the .txt remains for YOLO
                os.remove(full_path)

if __name__ == "__main__":
    process_data()
    print("All labels converted successfully!")