# YOLO Shoe Classification 

Ứng dụng Flask dùng YOLO để nhận dạng giày qua ảnh upload hoặc webcam realtime.

## Cấu trúc thư mục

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

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy web app

```bash
python app.py
```

## Tính năng

- Upload ảnh để nhận dạng loại giày
- Webcam realtime với YOLO
- Hiển thị nhãn dự đoán, confidence và bounding box
- Lưu ảnh upload vào `static/uploads/`
- Lưu ảnh ket qua vào `static/results/`

## Train lại model

```bash
python train.py --epochs 50 --imgsz 640 --batch 8
```

Sau khi train xong, file best model sẽ được copy vào:

```text
weights/best.pt
```

## Dataset

Dataset gồm Dataset hiện có tổng cộng 1,793 ảnh và 1,793 file label tương ứng.

Phân bố theo class:

## Classes

```text
0: boots
1: flip_flops
2: loafers
3: sandals
4: sneakers
5: soccer_shoes
```

## Lưu ý

Dataset hiện tại được chuyển từ dataset classification, nên bounding box trong `dataset/labels/` là box phụ toàn ảnh. Nếu muốn bounding box ôm sát vật thể, cần annotate lại bằng Roboflow rồi train lại model.
