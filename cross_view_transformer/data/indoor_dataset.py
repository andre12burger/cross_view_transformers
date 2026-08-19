import json
import torch
import cv2
import numpy as np
import bisect
from pathlib import Path
from torch.utils.data import Dataset
import torch.nn.functional as F

def get_data(**kwargs):
    dataset_dir = kwargs.pop('dataset_dir')
    labels_dir = kwargs.pop('labels_dir')
    split = kwargs.pop('split')
    return [IndoorDataset(dataset_dir=dataset_dir, labels_dir=labels_dir, split=split, **kwargs)]

class IndoorDataset(Dataset):
    def __init__(self, dataset_dir, labels_dir, split, **kwargs):
        self.root = Path(dataset_dir)
        self.split_file = self.root / 'manifests' / f'{split}.json'
        
        with open(self.root / 'matrizes_finais_bev.json', 'r') as f:
            metadata = json.load(f)
            
        self.metadata = {}
        self.available_timestamps = []
        
        for item in metadata:
            ts_float = float(item['timestamp'])
            self.metadata[ts_float] = item
            self.available_timestamps.append(ts_float)
            
        self.available_timestamps.sort()

        self.camera_mapping = {
            "camera_left_calib_link": "fisheye_left",
            "camera_right_calib_link": "fisheye_right",
            "camera_zed_left_calib_link": "zed_left",
            "camera_zed_right_calib_link": "zed_right"
        }

        self.samples = []
        if self.split_file.exists():
            with open(self.split_file, 'r') as f:
                raw_tokens = json.load(f)
            
            count_ignored_mat = 0
            count_ignored_png = 0
            
            for item in raw_tokens:
                record_name, token = item.split('/')
                target = float(token)
                
                if not self.available_timestamps:
                    count_ignored_mat += 1
                    continue
                    
                pos = bisect.bisect_left(self.available_timestamps, target)
                if pos == 0:
                    closest = self.available_timestamps[0]
                elif pos == len(self.available_timestamps):
                    closest = self.available_timestamps[-1]
                else:
                    before = self.available_timestamps[pos - 1]
                    after = self.available_timestamps[pos]
                    closest = after if (after - target) < (target - before) else before
                
                # BUSCA CORRETA PELO DATASET NOVO COM AS 161 IMAGENS
                mask_path = self.root / record_name / 'annotations' / 'segmentation' / 'semantic' / f'{token}.png'
                
                # Tolerância de 1.5s para lidar com o lag do ROS
                if abs(closest - target) > 1.5:
                    count_ignored_mat += 1
                elif not mask_path.exists():
                    count_ignored_png += 1
                else:
                    self.samples.append({
                        'record': record_name, 
                        'token': token,
                        'matched_ts': closest
                    })
                    
            print(f"📊 Split '{split}': {len(self.samples)} válidos | {count_ignored_mat} s/ matriz | {count_ignored_png} s/ .png")
        else:
            raise FileNotFoundError(f"Arquivo de split JSON não encontrado: {self.split_file}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        record_name = sample['record']
        token = sample['token']
        matched_ts = sample['matched_ts']
        
        item = self.metadata[matched_ts]

        images = []
        for json_cam_name, folder_name in self.camera_mapping.items():
            img_path = self.root / record_name / "data" / folder_name / f"{token}.png"
            img = cv2.imread(str(img_path))
            
            if img is None:
                img = np.zeros((720, 1280, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (1280, 720))
                
            images.append(torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0)

        # 1. Carrega a máscara PNG sem misturar as cores das classes (IMREAD_UNCHANGED)
        mask_path = self.root / record_name / 'annotations' / 'segmentation' / 'semantic' / f'{token}.png'
        
        if mask_path.exists():
            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            
            # Se o ROS salvou o PNG como RGB (3 canais) por engano, pegamos só o primeiro canal para achar as classes
            if len(mask_img.shape) == 3:
                mask_img = mask_img[:, :, 0]
                
            # 2. Deformação para BEV (O Cone original do seu código)
            src = np.float32([[200, 300], [1080, 300], [0, 720], [1280, 720]])
            dst = np.float32([[0, 0], [200, 0], [0, 200], [200, 200]])
            M = cv2.getPerspectiveTransform(src, dst)
            
            bev_2d = cv2.warpPerspective(mask_img, M, (200, 200), flags=cv2.INTER_NEAREST)
            
            # 3. Transforma o mapa num tensor limpo de 9 classes (One-Hot Encoding)
            bev_tensor_2d = torch.from_numpy(bev_2d).long()
            bev_tensor_2d = torch.clamp(bev_tensor_2d, 0, 8)
            bev_tensor = F.one_hot(bev_tensor_2d, num_classes=9).permute(2, 0, 1).float()
            
        else:
            bev_tensor = torch.zeros((9, 200, 200), dtype=torch.float32)

        data = {
            'token': token,
            'image': torch.stack(images),
            'intrinsics': torch.eye(3).repeat(4, 1, 1).float(),
            'extrinsics': torch.stack([torch.tensor(np.array(item['sensors'][k]), dtype=torch.float32) for k in self.camera_mapping.keys()]),
            'bev': bev_tensor,
            'center': torch.zeros((1, 200, 200), dtype=torch.float32),
            'visibility': torch.full((200, 200), 255, dtype=torch.float32)
        }
        return data