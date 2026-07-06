import json
import torch
import cv2
import numpy as np
import bisect
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset

# CORREÇÃO AQUI: Agora a função aceita apenas **kwargs, evitando o conflito de argumentos
def get_data(**kwargs):
    # Extraímos os valores do dicionário enviado pelo Hydra
    dataset_dir = kwargs.pop('dataset_dir')
    labels_dir = kwargs.pop('labels_dir')
    split = kwargs.pop('split')
    
    return [IndoorDataset(dataset_dir=dataset_dir, labels_dir=labels_dir, split=split, **kwargs)]

class IndoorDataset(Dataset):
    def __init__(self, dataset_dir, labels_dir, split, **kwargs):
        self.root = Path(dataset_dir)
        self.labels_root = Path(labels_dir)
        self.split_file = self.root / 'splits' / f'{split}.txt'
        
        # Carrega o JSON de calibração
        with open(self.root / 'matrizes_finais_bev.json', 'r') as f:
            metadata = json.load(f)

        self.metadata = {
            str(item['timestamp']): item for item in metadata
        }

        for item in metadata:
            self.metadata.setdefault(f"{item['timestamp']:.6f}", item)
            
        with open(self.split_file, 'r') as f:
            raw_tokens = [line.strip() for line in f.readlines() if line.strip()]
            
        self.camera_mapping = {
            "camera_left_calib_link": "fisheye_left",
            "camera_right_calib_link": "fisheye_right",
            "camera_zed_left_calib_link": "zed_left",
            "camera_zed_right_calib_link": "zed_right"
        }

        self.record_roots = sorted(
            [path for path in self.root.glob('*record_*') if path.is_dir()],
            key=lambda path: path.name,
        )

        self.source_root = self.record_roots[0].resolve().parent if self.record_roots else self.root

        self.record_frame_index = []
        for record_dir in self.record_roots:
            left_dir = record_dir / 'data' / 'fisheye_left'
            frame_tokens = sorted(float(path.stem) for path in left_dir.glob('*.png'))
            self.record_frame_index.append((record_dir, frame_tokens))

        self.tokens = []
        for token in raw_tokens:
            try:
                self._resolve_frame(token)
            except FileNotFoundError:
                continue
            self.tokens.append(token)

    def _resolve_frame(self, token: str):
        exact_name = f'{token}.png'
        rounded_name = f'{float(token):.6f}.png'
        camera_names = list(self.camera_mapping.values())

        for record_dir, frame_tokens in self.record_frame_index:
            left_dir = record_dir / 'data' / 'fisheye_left'
            if (left_dir / exact_name).exists() and all((record_dir / 'data' / camera / exact_name).exists() for camera in camera_names):
                return record_dir, token
            if (left_dir / rounded_name).exists() and all((record_dir / 'data' / camera / rounded_name).exists() for camera in camera_names):
                return record_dir, f'{float(token):.6f}'

        target = float(token)
        best_record = None
        best_token = None
        best_distance = None

        for record_dir, frame_tokens in self.record_frame_index:
            if not frame_tokens:
                continue

            position = bisect.bisect_left(frame_tokens, target)
            candidates = []
            if position < len(frame_tokens):
                candidates.append(frame_tokens[position])
            if position > 0:
                candidates.append(frame_tokens[position - 1])

            for local_token in candidates:
                file_token = f'{local_token:.6f}'
                if not all((record_dir / 'data' / camera / f'{file_token}.png').exists() for camera in camera_names):
                    continue

                distance = abs(local_token - target)
                if best_distance is None or distance < best_distance:
                    best_record = record_dir
                    best_token = local_token
                    best_distance = distance

        if best_record is None or best_distance is None:
            raise FileNotFoundError(f'Frame {token} não encontrado!')

        return best_record, f'{best_token:.6f}'

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        token = self.tokens[idx]
        item = self.metadata[token]
        found_path, file_token = self._resolve_frame(token)

        # Carregar Imagens
        images = []
        for json_cam, folder in self.camera_mapping.items():
            img_path = found_path / "data" / folder / f"{file_token}.png"
            img = cv2.imread(str(img_path))
            if img is None:
                raise ValueError(f"Imagem não encontrada em: {img_path}")
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (1280, 720))
            images.append(torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0)

        # Carregar Máscara BEV
        bev_path = self.source_root / 'consolidated' / 'annotations' / f'{file_token}.npy'
        if not bev_path.exists():
            bev_path = self.root / 'consolidated' / 'annotations' / f'{file_token}.npy'
        if not bev_path.exists():
            raise ValueError(f"Máscara BEV não encontrada em: {bev_path}")

        bev = np.load(bev_path)
        bev_tensor = torch.from_numpy(bev).permute(2, 0, 1).float().unsqueeze(0)
        bev_tensor = F.interpolate(bev_tensor, size=(200, 200), mode='nearest').squeeze(0)

        data = {
            'token': token,
            'image': torch.stack(images),
            'intrinsics': torch.eye(3).repeat(4, 1, 1).float(),
            'extrinsics': torch.stack([
                torch.tensor(np.array(item['sensors'][k]), dtype=torch.float32)
                for k in self.camera_mapping.keys()
            ]),
            'bev': bev_tensor,
            'center': torch.zeros((1, 200, 200), dtype=torch.float32),
            'visibility': torch.full((200, 200), 255, dtype=torch.float32)
        }

        if not torch.any(data['bev'] > 0):
            raise ValueError(f'BEV vazio para o frame {file_token}')

        return data