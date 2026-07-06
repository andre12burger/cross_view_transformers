import json
import torch
import numpy as np
import cv2
from pathlib import Path

def get_data(dataset_dir, labels_dir, split, **kwargs):
    # O JSON com a matemática das câmeras
    json_path = Path(dataset_dir) / 'matrizes_finais_bev.json'
    full_data = json.loads(json_path.read_text())
    
    return [IndoorRealDataset(full_data, dataset_dir)]

class IndoorRealDataset(torch.utils.data.Dataset):
    def __init__(self, data, dataset_dir, transform=None):
        self.samples = data
        self.dataset_dir = Path(dataset_dir) # Aponta para /mnt/53cbd82b-.../datasets/indoor
        self.transform = transform
        
        # Mapeamento: "Nome da Câmera no JSON" -> "Nome da Pasta Física"
        self.camera_mapping = {
            "camera_left_calib_link": "fisheye_left",
            "camera_right_calib_link": "fisheye_right",
            "camera_zed_left_calib_link": "zed_left",
            "camera_zed_right_calib_link": "zed_right"
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        raw_timestamp = float(item['timestamp'])
        
        # O ROS/Numpy salva arquivos arredondados para 6 casas decimais
        # Isso converte 1760532874.7048566 -> "1760532874.704857"
        ts_str = f"{raw_timestamp:.6f}"
        
        image_tensors = []
        extrinsics_list = []
        
        # ========================================================
        # 1. LER AS IMAGENS ORIGINAIS E SUAS MATRIZES
        # ========================================================
        for json_cam_name, folder_name in self.camera_mapping.items():
            
            # Vai buscar em: indoor/consolidated/data/fisheye_left/1760532874.704857.png
            img_path = self.dataset_dir / "consolidated" / "data" / folder_name / f"{ts_str}.png"
            
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Imagem não encontrada: {img_path}")
                
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (1280, 720)) # Ajuste pro tamanho que o modelo espera
            
            # Formato do PyTorch [C, H, W]
            img = img.transpose((2, 0, 1))
            img_tensor = torch.from_numpy(img).float() / 255.0
            image_tensors.append(img_tensor)
            
            # Pega a extrínseca correta do JSON para esta câmera
            cam_extrinsic = np.array(item['sensors'][json_cam_name]).astype(np.float32)
            extrinsics_list.append(torch.tensor(cam_extrinsic))

        images_stacked = torch.stack(image_tensors)
        extrinsics_stacked = torch.stack(extrinsics_list)
        
        # ========================================================
        # 2. LER O GROUND TRUTH ORIGINAL DE SEGMENTAÇÃO (BEV)
        # ========================================================
        # Vai buscar em: indoor/consolidated/segmentation/semantic/1760532874.704857.png
        bev_path = self.dataset_dir / "consolidated" / "segmentation" / "semantic" / f"{ts_str}.png"
        
        bev_img = cv2.imread(str(bev_path), cv2.IMREAD_GRAYSCALE)
        if bev_img is None:
             raise FileNotFoundError(f"Máscara BEV não encontrada: {bev_path}")
             
        # O modelo costuma prever num grid padrão (ex: 200x200). 
        # INTER_NEAREST garante que os IDs de classe não virem números decimais borrados
        bev_img = cv2.resize(bev_img, (200, 200), interpolation=cv2.INTER_NEAREST)
        
        # Se a sua anotação for binária (0 fundo, 255 linha/obstáculo), normalizamos para [0, 1]
        bev_tensor = torch.from_numpy(bev_img).unsqueeze(0).float() / 255.0

        # Para o centro (se o modelo pedir), como você pode não ter uma máscara explícita de "centro",
        # Podemos inicializar com zeros, ou você pode carregar uma se tiver gerado
        center_tensor = torch.zeros((1, 200, 200)).float()

        # ========================================================
        # 3. CONSTRUIR O DICIONÁRIO FINAL
        # ========================================================
        ego_pose = np.array(item['ego_pose']).astype(np.float32)
        intrinsics_stacked = torch.eye(3).unsqueeze(0).repeat(4, 1, 1).float()

        data = {
            'token': ts_str,
            'scene': ts_str,
            'intrinsics': intrinsics_stacked,
            'extrinsics': extrinsics_stacked,
            'image': images_stacked, 
            'view': torch.tensor(ego_pose).float(),
            'bev': bev_tensor,       # <- O target de aprendizado!
            'center': center_tensor,
            'visibility': torch.full((200, 200), 255, dtype=torch.uint8)
        }
        
        return data