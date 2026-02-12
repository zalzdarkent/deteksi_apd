import os
import shutil
import yaml

# Kelas yang ingin dipertahankan (10 kelas)
new_class_names = [
    'Gloves', 'NO-Gloves', 'Goggles', 'NO-Goggles',
    'Hardhat', 'NO-Hardhat', 'Mask', 'NO-Mask',
]

# Path ke data.yaml
yaml_path = 'archive/data.yaml'

# Folder label dan gambar
folders = [
    ('archive/train/labels', 'archive/train/images'),
    ('archive/valid/labels', 'archive/valid/images'),
    ('archive/test/labels', 'archive/test/images')
]

# Mapping class lama ke baru
def get_class_mapping():
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    old_names = data['names']
    mapping = {}
    for idx, name in enumerate(old_names):
        if name in new_class_names:
            mapping[idx] = new_class_names.index(name)
    return mapping

def process_labels():
    mapping = get_class_mapping()
    for label_dir, image_dir in folders:
        if not os.path.exists(label_dir):
            continue
        for fname in os.listdir(label_dir):
            if not fname.endswith('.txt'):
                continue
            label_path = os.path.join(label_dir, fname)
            with open(label_path, 'r') as f:
                lines = f.readlines()
            new_lines = []
            for line in lines:
                if not line.strip():
                    continue
                parts = line.split()
                class_id = int(parts[0])
                if class_id in mapping:
                    parts[0] = str(mapping[class_id])
                    new_lines.append(' '.join(parts) + '\n')
            if new_lines:
                with open(label_path, 'w') as f:
                    f.writelines(new_lines)
            else:
                os.remove(label_path)
                # Hapus gambar jika label kosong
                img_name = os.path.splitext(fname)[0] + '.jpg'
                img_path = os.path.join(image_dir, img_name)
                if os.path.exists(img_path):
                    os.remove(img_path)
                img_name = os.path.splitext(fname)[0] + '.png'
                img_path = os.path.join(image_dir, img_name)
                if os.path.exists(img_path):
                    os.remove(img_path)

def update_yaml():
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    data['names'] = new_class_names
    data['nc'] = len(new_class_names)
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)

if __name__ == '__main__':
    process_labels()
    update_yaml()
    print('Selesai filter dataset dan update data.yaml!')
