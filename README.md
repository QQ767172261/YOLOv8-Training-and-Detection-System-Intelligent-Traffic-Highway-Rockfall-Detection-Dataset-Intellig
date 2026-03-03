道路落石及障碍物检测数据集【共2套】

第一套：
智慧化道路落石检测数据集
nc一类:shitou

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dedc17d03d3347469d5b33b8fd69b96e.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e8886d5093024be8a332771979fd9285.png)
第二套：6类 道路障碍物检测数据集 落石 滑坡检测数据集
 6 names: ['Car', 'Motorcycle', 'People', 'shitou', 'Warning-Crash', 'landslide']
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/698cd6f339b7490fb03869507aae7097.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f43d847ebe2c4f1f8eedd6e97344716e.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fdf021f5c8c04bb88da8841d311a0bd1.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2eb16e2936d7429198ec0128d787b94b.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/51b59a3442184548a1deb47f276cc3c1.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fa53dd6f5e254eedbd86adb060f586f4.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/36a2b263162543f99b9c1fb5b313eb3b.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9b51bec575ef42549ac7ac116bdd19f8.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5b38102cb24b4ea5bf00236c1753edaf.png)
完整 YOLOv8 训练与检测系统方案，包含：

✅ 数据集说明  
✅ `dataset.yaml` 配置  
✅ YOLOv8 训练代码（支持自定义参数）  
✅ 推理与可视化脚本  
✅ 类别中文对照表  

---

### 📊 一、数据集信息

- **图像总数**：未明确给出，但已划分 `train` / `valid` / `test` 三部分  
- **标注格式**：YOLO 格式（每张 `.jpg` 对应一个 `.txt`）  
- **类别数量**：6 类  
- **类别名称（英文 → 中文）**：

| 英文标签 | 中文含义 | 说明 |
|----------|--------|------|
| `Car` | 汽车 | 正常行驶车辆 |
| `Motorcycle` | 摩托车 | 两轮机动车 |
| `People` | 行人 | 路面人员 |
| `shitou` | 落石 | 公路上的散落石块（⚠️建议统一为英文如 `fallen_rock`） |
| `Warning-Crash` | 碰撞/事故预警 | 可能表示事故车辆或危险状态 |
| `landslide` | 山体滑坡 | 大规模地质灾害区域 |

> 💡 建议：将 `shitou` 改为 `fallen_rock` 以符合命名规范，避免非 ASCII 字符问题。

---

### 📁 二、数据集目录结构

请确保您的数据组织如下：

```bash
road_hazard_dataset/
├── train/
│   ├── images/    # .jpg
│   └── labels/    # .txt
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── dataset.yaml
```

---

### 📄 三、`dataset.yaml` 配置文件

```yaml
# dataset.yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 6
names: ['Car', 'Motorcycle', 'People', 'shitou', 'Warning-Crash', 'landslide']
```

> ⚠️ 注意：YOLO 要求 `labels/` 文件夹与 `images/` 同级且同名。  
> 若当前只有 `images/` 而无 `labels/`，需确保 `.txt` 文件放在对应 `labels/` 目录中。

---

### 🚀 四、YOLOv8 训练代码（`train.py`）

```python
# train.py
from ultralytics import YOLO

def main():
    # 选择模型大小（n/s/m/l/x）
    model = YOLO('yolov8s.pt')  # 推荐从 yolov8s 开始

    # 开始训练
    results = model.train(
        data='dataset.yaml',      # 数据配置文件路径
        epochs=100,               # 训练轮数（可设为 150）
        imgsz=640,                # 输入图像尺寸
        batch=16,                 # 批次大小（根据 GPU 显存调整）
        name='road_hazard_yolov8s',
        optimizer='AdamW',
        lr0=0.001,
        weight_decay=0.0005,
        mosaic=0.5,               # Mosaic 数据增强
        mixup=0.2,
        hsv_h=0.015,              # 色调增强
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,             # 旋转增强
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,               # 左右翻转
        device=0,                 # 使用 GPU 0；多卡用 [0,1]
        workers=4,
        save=True,
        save_period=10,           # 每10轮保存一次
        exist_ok=False            # 是否覆盖已有实验
    )

if __name__ == '__main__':
    main()
```

---

### 🔍 五、推理与可视化（`detect.py`）

```python
# detect.py
from ultralytics import YOLO
import cv2

# 加载训练好的最佳模型
model = YOLO('runs/detect/road_hazard_yolov8s/weights/best.pt')

def detect_image(img_path, conf_thres=0.3):
    results = model(img_path, conf=conf_thres)
    annotated = results[0].plot()  # 自动绘制框和标签
    cv2.imshow("Road Hazard Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # 或保存
    # cv2.imwrite("output.jpg", annotated)

# 示例
detect_image("test_image.jpg")
```

---

### 🖥️ 六、批量测试 & 评估（可选）

```python
# evaluate.py
from ultralytics import YOLO

model = YOLO('runs/detect/road_hazard_yolov8s/weights/best.pt')
metrics = model.val(data='dataset.yaml', split='test')
print(f"mAP50: {metrics.box.map50:.3f}")
print(f"mAP50-95: {metrics.box.map:.3f}")
```

---

### ✅ 七、部署建议

1. **导出 ONNX 模型**（用于边缘设备）：
   ```python
   model.export(format='onnx', imgsz=640, opset=12)
   ```

2. **部署到无人机/路侧摄像头**：
   - 使用 NVIDIA Jetson + TensorRT 加速
   - 或 OpenVINO（Intel 设备）

3. **Web 系统集成**：
   - Flask/FastAPI 提供 API
   - 前端上传图像 → 返回检测结果 JSON

---

### ⚠️ 八、注意事项

1. **类别命名问题**：  
   `shitou` 和 `Warning-Crash` 包含中文拼音和连字符，虽 YOLOv8 支持，但建议统一为英文下划线格式，例如：
   ```yaml
   names: ['car', 'motorcycle', 'people', 'fallen_rock', 'crash_warning', 'landslide']
   ```

2. **数据平衡**：  
   检查 `fallen_rock` 和 `landslide` 是否样本较少？若少于 500 张，建议使用 **过采样** 或 **CutMix** 增强。

3. **小目标优化**：  
   落石通常较小，可：
   - 使用 `imgsz=1280`
   - 添加 P2 检测头（需修改模型结构）
   - 启用 `close_mosaic=10`（最后10轮关闭 Mosaic）

---


该系统可用于 **智慧交通、山区公路监控、应急预警平台**，有效提升道路安全水平。
