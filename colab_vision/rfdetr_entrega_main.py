"""Entrada de entrega: python main.py detect --input DATOS --output pred.json --device cuda."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    detect = tasks.add_parser('detect')
    detect.add_argument('--input', type=Path, required=True)
    detect.add_argument('--output', type=Path, required=True)
    detect.add_argument('--device', choices=('cuda', 'cpu'), default='cpu')
    detect.add_argument('--image-ids', type=int, nargs='+')
    detect.add_argument('--profile-path', type=Path, help='Perfil opcional; solo se puede escribir dentro de /tmp')
    args = parser.parse_args()
    if args.profile_path is not None and not args.profile_path.resolve().is_relative_to(Path('/tmp')):
        parser.error('--profile-path debe estar dentro de /tmp')
    # Las bibliotecas solo pueden escribir cachés temporales, nunca en la entrada o la entrega.
    cache = Path('/tmp/g3_rfdetr_cache')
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
    from src.rfdetr_inference import load_model, predict
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA no disponible')
        torch.cuda.reset_peak_memory_stats()
    root = Path(__file__).resolve().parent
    config = json.loads((root / 'weights/inference.json').read_text())
    calibrator_path = root / 'weights/calibrador.json'
    calibrator = json.loads(calibrator_path.read_text()) if calibrator_path.is_file() else None
    model = load_model(root / 'weights/detector.pth', config['resolution'], args.device)
    predictions = predict(model, args.input, args.output, args.device,
                          image_ids=args.image_ids, calibrator=calibrator)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    if args.profile_path is not None:
        args.profile_path.write_text(json.dumps({
            'internal_seconds': perf_counter()-started,
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if args.device == 'cuda' else None,
            'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
            'detections': len(predictions), 'calibrated': calibrator is not None,
        }, indent=2))


if __name__ == '__main__':
    main()
