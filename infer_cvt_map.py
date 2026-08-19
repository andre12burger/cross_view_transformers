import os
import json
import torch
import cv2
import numpy as np
from pathlib import Path
import yaml
from hydra.utils import instantiate
from cross_view_transformer.data.indoor_dataset import IndoorDataset
from cross_view_transformer.visualizations.nuscenes_viz import NuScenesViz
from cross_view_transformer.common import load_backbone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

CLASS_NAMES = [
    "Background", "Carga", "Empilhadeira", "Estrutura", 
    "Humano", "Maquina", "Navegavel", "Obstrucao", "Portapalete"
]

CLASS_COLORS_RGB = [
    (0, 0, 0),
    (138, 43, 226),
    (255, 140, 0),
    (255, 255, 0),
    (0, 170, 255),
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (205, 133, 63)
]

def load_odometry_list(json_path):
    odom_list = []
    if json_path.exists():
        with open(json_path, 'r') as f:
            raw_data = json.load(f)
            if isinstance(raw_data, list):
                for item in raw_data:
                    if isinstance(item, dict) and "timestamp" in item and "ego_pose" in item:
                        t = float(item["timestamp"])
                        pose = np.array(item["ego_pose"])
                        odom_list.append((t, pose))
    print(f"Total de registros de odometria carregados: {len(odom_list)}")
    return odom_list

def extract_timestamp(token_val):
    if isinstance(token_val, (list, tuple)): 
        token_val = token_val[0]
    if torch.is_tensor(token_val): 
        token_val = token_val.item()
    token_str = str(token_val).replace("tensor", "").strip("()[]'")
    if "/" in token_str:
        token_str = token_str.split("/")[-1]
    return float(token_str)

def get_matrix_for_token(token_val, odom_list):
    if not odom_list:
        return None
    try:
        target_t = extract_timestamp(token_val)
    except Exception:
        return None
    
    closest = min(odom_list, key=lambda x: abs(x[0] - target_t))
    if abs(closest[0] - target_t) < 1.5:
        return closest[1]
    return None

def project_official_bev_on_map(bev_pred_rgb, static_map, robot_matrix, map_res=0.05, map_origin=[0,0]):
    """
    Projeta a predição BEV oficial alinhada corretamente para a frente do robô.
    """
    overlay = static_map.copy()
    h_map, w_map = overlay.shape[:2]
    
    if robot_matrix is None:
        cv2.putText(overlay, "Odometria Ausente", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 5)
        crop = overlay
    else:
        rx, ry = robot_matrix[0, 3], robot_matrix[1, 3]
        yaw = np.arctan2(robot_matrix[1, 0], robot_matrix[0, 0])
        
        px_robot = (rx - map_origin[0]) / map_res
        py_robot = h_map - ((ry - map_origin[1]) / map_res)
        
        # Fator de escala manual para testes (ex: 0.7 para reduzir 30%)
        fator_usuario = 0.6 
        
        scale = ((20.0 / 200.0) / map_res) * fator_usuario
        new_size = int(200 * scale)
        
        bev_scaled = cv2.resize(bev_pred_rgb, (new_size, new_size), interpolation=cv2.INTER_NEAREST)
        
        anchor_x = new_size // 2
        anchor_y = new_size
        
        # Correção da orientação: Ajusta o ângulo para alinhar perfeitamente com a frente do robô
        yaw_deg = np.degrees(yaw)
        rot_angle = yaw_deg - 90  # Corrige o offset do referencial de imagem para o ROS
        
        M = cv2.getRotationMatrix2D((anchor_x, anchor_y), rot_angle, 1.0)
        M[0, 2] += (px_robot - anchor_x)
        M[1, 2] += (py_robot - anchor_y)
        
        bev_bgr = cv2.cvtColor(bev_scaled, cv2.COLOR_RGB2BGR)
        
        mask = np.any(bev_bgr > 10, axis=-1).astype(np.uint8) * 255
        
        warped_bev = cv2.warpAffine(bev_bgr, M, (w_map, h_map), flags=cv2.INTER_NEAREST, borderValue=(0,0,0))
        warped_mask = cv2.warpAffine(mask, M, (w_map, h_map), flags=cv2.INTER_NEAREST, borderValue=0)
        
        indices = warped_mask > 0
        overlay[indices] = cv2.addWeighted(overlay[indices], 0.3, warped_bev[indices], 0.7, 0)
        
        cv2.circle(overlay, (int(px_robot), int(py_robot)), 12, (0, 255, 255), -1)
        end_x = int(px_robot + 35 * np.cos(yaw))
        end_y = int(py_robot - 35 * np.sin(yaw))
        cv2.arrowedLine(overlay, (int(px_robot), int(py_robot)), (end_x, end_y), (0, 255, 255), 4)

        crop_radius = 450
        x0, x1 = max(0, int(px_robot - crop_radius)), min(w_map, int(px_robot + crop_radius))
        y0, y1 = max(0, int(py_robot - crop_radius)), min(h_map, int(py_robot + crop_radius))
        crop = overlay[y0:y1, x0:x1]

    return cv2.cvtColor(cv2.resize(crop, (800, 800)), cv2.COLOR_BGR2RGB)

def main():
    output_dir = Path("logs/visualizacoes/experimento_01")
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_dir = "/workspace/datasets/indoor_consolidated"
    print("Carregando dataset de validação...")
    dataset = IndoorDataset(dataset_dir=dataset_dir, labels_dir=dataset_dir, split="val")
    
    json_path = Path(dataset_dir) / "matrizes_finais_bev.json"
    odometry_list = load_odometry_list(json_path)
    
    map_dir = Path(dataset_dir) / "mapa_plastipak"
    if not map_dir.exists():
        map_dir = Path("/mnt/53cbd82b-cb4d-4d12-af28-db5560fa258d/datasets/BEVLOG/finetunning/mapa_plastipak")
        
    valid_maps = list(map_dir.glob("*.png")) + list(map_dir.glob("*.jpg")) + list(map_dir.glob("*.pgm"))
    static_map = cv2.imread(str(valid_maps[0])) if valid_maps else np.ones((2000, 2000, 3), dtype=np.uint8) * 30
    
    map_res, map_origin = 0.05, [0, 0]
    yaml_paths = list(map_dir.glob("*.yaml"))
    if yaml_paths:
        with open(yaml_paths[0], 'r') as f:
            meta = yaml.safe_load(f)
            map_res = meta.get('resolution', 0.05)
            map_origin = meta.get('origin', [0, 0])

    list_ckpts = list(Path("logs").rglob("*.ckpt"))
    if not list_ckpts:
        raise FileNotFoundError("Nenhum checkpoint (.ckpt) foi encontrado na pasta logs!")
        
    ckpt_path = str(sorted(list_ckpts, key=os.path.getmtime)[-1])
    print(f"Checkpoint selecionado automaticamente: {ckpt_path}")

    model = load_backbone(ckpt_path, prefix='backbone')
    visualizer = NuScenesViz(label_indices=[[0], [1], [2], [3], [4], [5], [6], [7], [8]])
    
    model.cuda().eval()
    timestamps_processados = []

    print("\nExecutando inferência e projeção oficial orientada para a frente...")
    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            token_val = sample["token"]
            
            batch = {}
            for k, v in sample.items():
                batch[k] = v.unsqueeze(0).cuda() if isinstance(v, torch.Tensor) else [v]
            
            preds = model(batch)
            if not isinstance(preds, dict):
                preds = {'bev': preds}
            
            viz_outputs = visualizer(batch=batch, pred=preds)
            official_train_img = viz_outputs[0]
            
            bev_pred_rgb = visualizer.visualize_pred(batch['bev'][0], preds['bev'][0])
            
            matrix = get_matrix_for_token(token_val, odometry_list)
            map_rgb = project_official_bev_on_map(
                bev_pred_rgb, static_map, matrix, map_res, map_origin
            )
            
            fig = plt.figure(figsize=(24, 10), facecolor="#1c1c1c")
            gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0])
            
            ax1 = fig.add_subplot(gs[0])
            ax1.imshow(official_train_img)
            ax1.axis("off")
            ax1.set_title("Visualização Oficial de Treinamento", color="white", fontsize=18, pad=12)
            
            ax2 = fig.add_subplot(gs[1])
            ax2.imshow(map_rgb)
            ax2.axis("off")
            token_str = str(token_val).replace("tensor", "").strip("()[]'")
            ax2.set_title(f"Mapa Plastipak | Token: {token_str[-12:]}", color="white", fontsize=18, pad=12)
            
            legend_elements = [Patch(facecolor=[c/255 for c in color], label=name) 
                               for name, color in zip(CLASS_NAMES[1:], CLASS_COLORS_RGB[1:])]
            ax2.legend(handles=legend_elements, loc="center left", bbox_to_anchor=(1.02, 0.5), 
                       facecolor="#2e2e2e", edgecolor="none", labelcolor="white", fontsize=14)
            
            frame_path = frames_dir / f"{idx:04d}_composite.png"
            fig.savefig(frame_path, facecolor=fig.get_facecolor(), bbox_inches='tight', dpi=100)
            plt.close(fig)
            
            timestamps_processados.append(f"{idx:04d}")
            if (idx + 1) % 5 == 0: print(f"  [{idx + 1}/{len(dataset)}] Cenas processadas...")

    video_path = output_dir / "video_navegacao_completo.mp4"
    if timestamps_processados:
        first_img = cv2.imread(str(frames_dir / f"{timestamps_processados[0]}_composite.png"))
        h, w = first_img.shape[:2]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
        for t in timestamps_processados:
            writer.write(cv2.imread(str(frames_dir / f"{t}_composite.png")))
        writer.release()
        print(f"\nVídeo MP4 gerado com sucesso em: {video_path}")

if __name__ == "__main__":
    main()