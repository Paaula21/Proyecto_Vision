"""Entrada de entrega: python main.py detect --input DATOS --output pred.json --device cuda."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import gettempdir
from time import perf_counter

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    detect = tasks.add_parser('detect')
    detect.add_argument('--input', type=Path, required=True)
    detect.add_argument('--output', type=Path, required=True)
    detect.add_argument('--device', choices=('cuda', 'cpu'), default='cpu')
    detect.add_argument('--weights-dir', type=Path, help='Carpeta con los pesos y la configuración')
    detect.add_argument('--image-ids', type=int, nargs='+')
    detect.add_argument('--profile-path', type=Path, help='Perfil opcional dentro de la carpeta temporal del sistema')
    args = parser.parse_args()
    temp_root = Path(gettempdir()).resolve() if os.name == 'nt' else Path('/tmp')
    if args.profile_path is not None and not args.profile_path.resolve().is_relative_to(temp_root):
        parser.error(f'--profile-path debe estar dentro de {temp_root}')
    # Las bibliotecas solo pueden escribir cachés temporales, nunca en la entrada o la entrega.
    cache = temp_root / 'g3_rfdetr_cache'
    cache.mkdir(exist_ok=True)
    for name in ('RF_HOME', 'HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME'):
        os.environ[name] = str(cache / name.lower())
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if os.environ.get('G3_BLOCK_NETWORK') == '1':
        import socket
        def denied(*arguments, **keywords):
            raise RuntimeError('La prueba de entrega ha bloqueado la red')
        socket.socket.connect = denied
        socket.socket.connect_ex = denied
        socket.socket.sendto = denied
        socket.getaddrinfo = denied
    started = perf_counter()
    import torch
    from src.rfdetr_inference import load_model, predict, uses_grid
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA no disponible')
        torch.cuda.reset_peak_memory_stats()
    root = Path(__file__).resolve().parent
    weights_dir = args.weights_dir or root / 'weights'
    if args.weights_dir is None and not weights_dir.is_dir():
        weights_dir = root.parent / 'models/g3_mixto'
    config = json.loads((weights_dir / 'inference.json').read_text(encoding='utf-8'))
    views = config.get('views', 'full_plus_four_tiles')
    grid = uses_grid(views)
    border_weight = config.get('border_weight', 1.0)
    soft_fusion = config.get('soft_fusion', False)
    consensus = config.get('consensus', False)
    if consensus and not soft_fusion:
        raise ValueError('El consenso requiere Soft-NMS')
    calibrator_path = weights_dir / 'calibrador.json'
    calibrator = json.loads(calibrator_path.read_text()) if calibrator_path.is_file() else None
    if calibrator is not None and calibrator.get('views', 'full_plus_four_tiles') != views:
        raise ValueError('El calibrador se ajustó para una geometría de vistas distinta')
    model = load_model(weights_dir / 'detector.pth', config['resolution'], args.device)
    predictions = predict(model, args.input, args.output, args.device,
                          image_ids=args.image_ids, calibrator=calibrator, grid=grid,
                          border_weight=border_weight, soft_fusion=soft_fusion, consensus=consensus)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    if args.profile_path is not None:
        args.profile_path.write_text(json.dumps({
            'internal_seconds': perf_counter()-started,
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if args.device == 'cuda' else None,
            'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
            'detections': len(predictions), 'calibrated': calibrator is not None,
            'views': views, 'border_weight': border_weight,
            'soft_fusion': soft_fusion, 'consensus': consensus,
        }, indent=2))


if __name__ == '__main__':
    main()
