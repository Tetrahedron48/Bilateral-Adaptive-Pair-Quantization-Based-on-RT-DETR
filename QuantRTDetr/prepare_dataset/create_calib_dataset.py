import os
import json
import random
import shutil

# 假设原始图片和标注的路径如下
coco_images_dir = '../../data/coco/images/train2017/'
coco_annotations_file = '../../data/coco/annotations/instances_val2017.json'

# 设置输出目录
calibration_images_dir = '../../data/coco/images/calib2'
calibration_annotations_file = '../../data/coco/annotations/instances_calib2.json'

# 如果输出目录已存在，则删除并重新创建
if os.path.exists(calibration_images_dir):
    shutil.rmtree(calibration_images_dir)
os.makedirs(calibration_images_dir)

# 读取标注文件
with open(coco_annotations_file, 'r') as f:
    coco_annotations = json.load(f)

# 初始化校准集图像和标注的列表
calibration_images = []
calibration_annotations_dict = {'images': [], 'annotations': []}

# 从COCO标注中随机选择1024个图像
image_ids = coco_annotations['images']
random.shuffle(image_ids)
selected_image_ids = image_ids[:32]

# 遍历选定的图像ID
for img_id in selected_image_ids:
    # 获取图像文件名
    file_name = img_id['file_name']

    # 复制图像到校准集目录
    src_image_path = os.path.join(coco_images_dir, file_name)
    dst_image_path = os.path.join(calibration_images_dir, file_name)
    shutil.copy(src_image_path, dst_image_path)

    # 添加图像信息到校准集标注字典
    calibration_images.append(img_id)
    calibration_annotations_dict['images'].append(img_id)

    # 过滤并添加标注到校准集标注字典
    annotations_for_image = [ann for ann in coco_annotations['annotations'] if ann['image_id'] == img_id['id']]
    calibration_annotations_dict['annotations'].extend(annotations_for_image)

# 写入校准集的标注文件
with open(calibration_annotations_file, 'w') as f:
    json.dump(calibration_annotations_dict, f, indent=4)

print(f"成功创建校准集，包含{len(calibration_images)}个图像和{len(calibration_annotations_dict['annotations'])}个标注。")