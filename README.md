# Shoe Classification YOLO

Ung dung Flask dung YOLO de nhan dang giay qua anh upload hoac webcam realtime.

## Cau truc thu muc

```text
├── app.py
├── detect.py
├── requirements.txt
├── weights/
│   └── best.pt
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── style.css
│   ├── uploads/
│   └── results/
├── train.py
├── data.yaml
└── dataset/
    ├── images/
    └── labels/
```

## Cai dat

```bash
pip install -r requirements.txt
```

## Chay web app

```bash
python app.py
```

Mo trinh duyet tai:

```text
http://127.0.0.1:5000/
```

## Tinh nang

- Upload anh de nhan dang loai giay
- Webcam realtime voi YOLO
- Hien thi nhan du doan, confidence va bounding box
- Luu anh upload vao `static/uploads/`
- Luu anh ket qua vao `static/results/`

## Train lai model

```bash
python train.py --epochs 50 --imgsz 640 --batch 8
```

Sau khi train xong, file best model se duoc copy vao:

```text
weights/best.pt
```

## Dataset

Dataset theo format YOLO:

```text
dataset/
├── images/
└── labels/
```

File label co format:

```text
class_id x_center y_center width height
```

Vi du:

```text
4 0.5 0.5 1.0 1.0
```

## Classes

```text
0: boots
1: flip_flops
2: loafers
3: sandals
4: sneakers
5: soccer_shoes
```

## Luu y

Dataset hien tai duoc chuyen tu dataset classification, nen bounding box trong `dataset/labels/` la box phu toan anh. Neu muon bounding box om sat doi giay, can annotate lai bang LabelImg, CVAT hoac Roboflow roi train lai model.
