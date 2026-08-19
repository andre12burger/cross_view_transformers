import torch
import numpy as np
import cv2
from matplotlib.pyplot import get_cmap

# Cores padrão do sistema
COLORS = {
    'lane': (110, 110, 110), 'road_segment': (90, 90, 90),
    'road_divider': (255, 200, 0), 'lane_divider': (130, 130, 130),
    'car': (255, 158, 0), 'truck': (255, 99, 71), 'bus': (255, 127, 80),
    'trailer': (255, 140, 0), 'construction': (233, 150, 70), 'pedestrian': (0, 0, 230),
    'motorcycle': (255, 61, 99), 'bicycle': (220, 20, 60), 'nothing': (200, 200, 200)
}

def colorize(x, colormap=None):
    try:
        return (255 * get_cmap(colormap)(x)[..., :3]).astype(np.uint8)
    except:
        pass
    if x.dtype == np.float32:
        x = (255 * x).astype(np.uint8)
    if colormap is None:
        return x[..., None].repeat(3, 2)
    return cv2.applyColorMap(x, getattr(cv2, f'COLORMAP_{colormap.upper()}'))

def get_colors(semantics):
    return np.array([COLORS[s] for s in semantics], dtype=np.uint8)

def to_image(x):
    return (255 * x).byte().cpu().numpy().transpose(1, 2, 0)

def resize(src, dst=None, shape=None, idx=0):
    if dst is not None:
        ratio = dst.shape[idx] / src.shape[idx]
    elif shape is not None:
        ratio = shape[idx] / src.shape[idx]
    width = int(ratio * src.shape[1])
    height = int(ratio * src.shape[0])
    return cv2.resize(src, (width, height), interpolation=cv2.INTER_CUBIC)

class BaseViz:
    SEMANTICS = []

    def __init__(self, label_indices=None, colormap='inferno'):
        self.label_indices = label_indices
        self.colors = get_colors(self.SEMANTICS)
        self.colormap = colormap

    def visualize_pred(self, bev, pred, threshold=0.3):
        import cv2
        import numpy as np

        if isinstance(bev, torch.Tensor):
            bev = bev.cpu().numpy().transpose(1, 2, 0)
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy().transpose(1, 2, 0)

        # Mapeamento atualizado conforme suas 9 classes:
        # 0: background (preto), 1: carga, 2: empilhadeira, 3: estrutura, 
        # 4: humano, 5: maquina, 6: navegavel, 7: obstrucao, 8: portapalete
        color_map = {
            0: (0, 0, 0),        # 0: background (Preto)
            1: (138, 43, 226),   # 1: carga
            2: (255, 140, 0),    # 2: empilhadeira
            3: (255, 255, 0),    # 3: estrutura
            4: (0, 170, 255),    # 4: humano
            5: (0, 0, 255),      # 5: maquina
            6: (0, 255, 0),      # 6: navegavel
            7: (255, 0, 0),      # 7: obstrucao
            8: (205, 133, 63)    # 8: portapalete
        }

        if pred.shape[-1] > 1:
            # Pegar probabilidades e classes
            probs = pred.max(axis=-1)
            class_indices = pred.argmax(axis=-1)
            h, w = class_indices.shape
            
            # Fundo preto (0,0,0) por padrão
            result = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Aplica cor apenas se a confiança (probs) for > threshold
            # O ID 0 (preto) não precisa de máscara pois o fundo já é preto
            for class_idx, color in color_map.items():
                if class_idx == 0: continue # Pula o background (já é preto)
                
                mask = (class_indices == class_idx) & (probs > threshold)
                result[mask] = color
        else:
            result = colorize((255 * pred.squeeze(2)).astype(np.uint8), self.colormap)

        return result

    def visualize_bev(self, bev):
        if isinstance(bev, torch.Tensor):
            bev = bev.cpu().numpy().transpose(1, 2, 0)
        h, w, c = bev.shape
        assert c == len(self.SEMANTICS)
        eps = (1e-5 * np.arange(c))[None, None]
        idx = (bev + eps).argmax(axis=-1)
        val = np.take_along_axis(bev, idx[..., None], -1)
        empty = np.uint8(COLORS['nothing'])[None, None]
        result = (val * self.colors[idx]) + ((1 - val) * empty)
        return np.uint8(result)

    @torch.no_grad()
    def visualize(self, batch, pred=None, b_max=8, **kwargs):
        bev = batch['bev']
        batch_size = bev.shape[0]
        for b in range(min(batch_size, b_max)):
            if pred is not None:
                # Usando sigmoid para binário ousoftmax/logits conforme seu modelo
                right = self.visualize_pred(bev[b], pred['bev'][b])
            else:
                right = self.visualize_bev(bev[b])

            right = np.hstack([right])
            image = None if not hasattr(batch.get('image'), 'shape') else batch['image']

            if image is not None:
                imgs = [to_image(image[b][i]) for i in range(image.shape[1])]
                if len(imgs) == 6:
                    a, b_img = np.hstack(imgs[:3]), np.hstack(imgs[3:])
                    left = resize(np.vstack((a, b_img)), right)
                else:
                    left = np.hstack([resize(x, right) for x in imgs])
                yield np.hstack((left, right))
            else:
                yield right

    def __call__(self, batch=None, pred=None, **kwargs):
        return list(self.visualize(batch=batch, pred=pred, **kwargs))