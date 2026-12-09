"""Entrenamiento RF-DETR con las 200 fotos, métricas de train y paquete de entrega."""

import argparse
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import torchvision

from analysis.calibrar_mascaras import features, fit, quality_targets, rerank
from analysis.entrenar_competicion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.piloto_rfdetr import VERSION, NAMES, build_training, release


ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_SHA256 = '1708cfdd5c9e1f59bfec4df780e3660fc7f4913b6e9ab51a2e66d1e99320e67a'
METRICS = ('AP', 'AP50', 'AP75', 'AP_orange', 'AP_apple', 'AP_pear', 'AP_lemon',
           'AP_agnostic', 'accuracy', 'AP_small', 'AP_medium', 'AP_large')


def dataset_metadata(data, *, expected_images=200, expected_checksum=ANNOTATIONS_SHA256):
    raw = load_json(data / 'annotations.json')
    checksum = sha256(data / 'annotations.json')
    if expected_checksum is not None and checksum != expected_checksum:
        raise ValueError('Las anotaciones no son las 200 fotos originales del proyecto')
    images = raw['images']
    ids = [row['id'] for row in images]
    if len(ids) != expected_images or len(set(ids)) != len(ids):
        raise ValueError(f'Se requieren {expected_images} imágenes únicas')
    if {row['id']: row['name'] for row in raw['categories']} != dict(enumerate(NAMES, 1)):
        raise ValueError('Categorías incompatibles')
    listed = {row['id']: row for row in load_json(data / 'images.json')['images']}
    if set(listed) != set(ids):
        raise ValueError('images.json y annotations.json contienen otras imágenes')
    for row in images:
        if any(listed[row['id']].get(key) != row.get(key) for key in ('file_name', 'width', 'height')):
            raise ValueError('Las dimensiones o nombres de images.json no coinciden con las anotaciones')
        name = Path(row['file_name'])
        if str(name) != name.name or not (data / 'images' / name).is_file():
            raise ValueError(f'Imagen ausente o nombre inválido: {name}')
    return {'fold': 'all_200', 'species': 'all', 'train_ids': ids, 'val_ids': [],
            'annotations_sha256': checksum, 'validation_disabled': True,
            'metrics_role': 'training_only'}


def prepare_all_data(data, destination, metadata, *, mixed_crops=False):
    destination.mkdir(parents=True, exist_ok=True)
    train = destination / 'train'
    train.mkdir(exist_ok=True)
    raw = load_json(data / 'annotations.json')
    for image in raw['images']:
        source = (data / 'images' / image['file_name']).resolve()
        link = train / image['file_name']
        if link.exists() or link.is_symlink():
            if link.resolve() != source:
                raise ValueError(f'Enlace de datos incompatible: {link}')
        else:
            link.symlink_to(source)
    if mixed_crops:
        from analysis.recortes_entrenamiento_rfdetr import add_training_crops
        add_training_crops(data, train, raw)
    write_json(train / '_annotations.coco.json', raw)
    # RF-DETR construye también este lector, aunque no ejecutamos validación.
    # Es un alias explícito de train, nunca un conjunto de evaluación independiente.
    valid = destination / 'valid'
    if valid.exists() or valid.is_symlink():
        if not valid.is_symlink() or valid.resolve() != train.resolve():
            raise ValueError('La carpeta valid debe ser el alias técnico de train')
    else:
        valid.symlink_to('train', target_is_directory=True)
    write_json(destination / 'provenance.json', metadata)


def stop_at_completed_epoch(trainer, completed, target):
    if trainer.current_epoch+1 >= target and target in completed:
        trainer.should_stop = True


def train_all(args, metadata, *, smoke=False):
    from pytorch_lightning import Callback
    from rfdetr import RFDETRSegSmall
    output = args.output / 'training'
    output.mkdir(parents=True, exist_ok=True)
    target = 1 if smoke else 10
    marker = output / 'entrenamiento_completo.json'
    checkpoint = output / f'epoch_{target:03d}.pth'
    if marker.is_file():
        saved = load_json(marker)
        if saved['checkpoint_sha256'] != sha256(checkpoint):
            raise ValueError('Se ha alterado el checkpoint final')
        print('Entrenamiento final ya completado; se reutilizan sus pesos.', flush=True)
        return checkpoint
    progress_path = output / 'progreso.json'
    if checkpoint.is_file() and progress_path.is_file() and target in load_json(progress_path)['complete_epochs']:
        write_json(marker, {'epoch': target, 'checkpoint_sha256': sha256(checkpoint), 'metadata': metadata})
        return checkpoint
    resume = output / 'last.ckpt'
    if list(output.glob('epoch_*.pth')) and not resume.is_file():
        raise ValueError('Hay pesos parciales sin estado de optimizador; conserva esta salida y usa una nueva')
    torch.manual_seed(42)
    initial = RFDETRSegSmall(resolution=args.resolution, device=args.device, num_classes=4,
                             gradient_checkpointing=True, fused_optimizer=False, model_name='RFDETRSegSmall')
    pretrain = Path(initial.model_config.pretrain_weights)
    del initial
    release()
    # args.epochs=20 conserva el calendario del piloto. Se detiene por callback al completar 10.
    train_batches = len(metadata['train_ids']) if metadata.get('mixed_crops') else 1.0
    trainer, module, data_module, progress = build_training(
        args, metadata, args.dataset, output, pretrain, train_batches=train_batches)
    history_path = output / 'historial.json'

    class RecordAndStop(Callback):
        def __init__(self):
            self.losses = []
            self.started = None
            self.history = load_json(history_path) if history_path.is_file() else []

        def on_train_epoch_start(self, trainer, pl_module):
            self.losses = []
            self.started = perf_counter()
            self.history = [row for row in self.history if row['epoch'] <= trainer.current_epoch]
            print(f'Modelo final: época {trainer.current_epoch+1}/10 · 200 fotos', flush=True)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs.get('loss') if isinstance(outputs, dict) else outputs
            if loss is not None:
                value = float(loss.detach()) if torch.is_tensor(loss) else float(loss)
                if not math.isfinite(value):
                    raise ValueError('Loss no finita; no se continuará el entrenamiento')
                self.losses.append(value)

        def on_train_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch+1
            if epoch in progress.completed:
                elapsed = perf_counter()-self.started
                self.history.append({'epoch': epoch, 'seconds': elapsed,
                                     'mean_loss': sum(self.losses)/len(self.losses) if self.losses else None})
                write_json(history_path, self.history)
                print(f'Final: {epoch}/10 épocas · faltan ~{max(0,target-epoch)*elapsed/60:.1f} min', flush=True)
            stop_at_completed_epoch(trainer, progress.completed, target)

    trainer.callbacks.append(RecordAndStop())
    if smoke:
        trainer.limit_train_batches = 1
    assert trainer.max_epochs == 20 and trainer.limit_val_batches == 0
    was_resumed = resume.is_file()
    trainer.fit(module, datamodule=data_module, ckpt_path=str(resume) if was_resumed else None)
    finished = target in progress.completed and checkpoint.is_file()
    write_json(output / 'estado.json', {'complete_epochs': progress.completed, 'target_epoch': target,
                                      'complete': finished, 'resumed': was_resumed})
    del trainer, module, data_module, progress
    release()
    if not finished:
        raise RuntimeError('Se agotó el presupuesto antes de la época 10. Reejecuta la celda para reanudar desde el último hito.')
    write_json(marker, {'epoch': target, 'checkpoint_sha256': sha256(checkpoint), 'metadata': metadata})
    return checkpoint


def safe_metrics(metrics):
    return {key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in metrics.items()}


def create_package(package, checkpoint, code_archive, protocol):
    (package / 'weights').mkdir(parents=True, exist_ok=True)
    (package / 'src').mkdir(exist_ok=True)
    shutil.copyfile(ROOT / 'colab_vision/rfdetr_entrega_main.py', package / 'main.py')
    for name in ('rfdetr_inference.py', 'inference_recortes.py'):
        shutil.copyfile(ROOT / 'src' / name, package / 'src' / name)
    target = package / 'weights/detector.pth'
    if not target.is_file() or sha256(target) != sha256(checkpoint):
        shutil.copyfile(checkpoint, target)
    write_json(package / 'weights/inference.json', {'resolution': 768, 'views': 'full_plus_four_tiles',
               'threshold': 0.01, 'max_detections': 300, 'categories': dict(enumerate(NAMES, 1))})
    shutil.copyfile(ROOT / 'Startert Kit/evaluate.py', package / 'evaluar.py')
    shutil.copyfile(code_archive, package / 'entrenamiento_codigo.zip')
    write_json(package / 'entrenamiento_protocolo.json', protocol)
    # Par probado localmente en Python 3.12; los pesos guardados son tensores y configuración JSON.
    (package / 'requirements.txt').write_text(
        '--extra-index-url https://download.pytorch.org/whl/cu124\n'
        'torch==2.6.0+cu124\ntorchvision==0.21.0+cu124\n'
        'rfdetr==1.13.0\npycocotools==2.0.11\nnumpy==2.5.4\npillow==12.3.0\nscipy==1.18.1\n')
    (package / 'README.md').write_text('''# g3 · RF-DETR-Seg Small

Entrenado con las 200 imágenes y las cuatro especies. Checkpoint EMA de época 10,
con calendario de aprendizaje de 20 épocas, resolución 768 y cinco vistas.
La calibración se ajusta con predicciones del mismo modelo sobre train.
Las métricas incluidas son de entrenamiento; no representan el AP del test oculto.

Instalación (Python 3.12): `pip install -r requirements.txt`.
Inferencia sin Internet:
`python main.py detect --input /ruta/datos --output /tmp/predicciones.json --device cuda`
Entrada: images.json e images/. No se leen anotaciones durante la detección.
Métricas, si se dispone de anotaciones:
`python evaluar.py --gt /ruta/annotations.json --pred /tmp/predicciones.json --out /tmp/metricas.json`

El código de entrenamiento está en entrenamiento_codigo.zip. Extraerlo en otra
carpeta y seguir analysis/entrenamiento_final_rfdetr.md para reproducirlo.
Los checkpoints de optimizador, los datos y las predicciones no se incluyen en la entrega.
La medición en T4 no certifica el tiempo en una RTX 2060 de 6 GB.
''', encoding='utf-8')


def run_offline(package, data, output, device):
    with tempfile.TemporaryDirectory(prefix='g3_rf_profile_', dir='/tmp') as temporary:
        profile_path = Path(temporary) / 'perfil.json'
        environment = os.environ.copy()
        environment.update(G3_BLOCK_NETWORK='1', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', MPLCONFIGDIR=str(Path(temporary) / 'matplotlib'))
        started = perf_counter()
        subprocess.run([sys.executable, '-B', 'main.py', 'detect', '--input', str(data.resolve()),
                        '--output', str(output.resolve()), '--device', device, '--profile-path', str(profile_path)],
                       cwd=package, env=environment, timeout=1200, check=True)
        profile = load_json(profile_path)
        profile['wall_seconds_including_python_imports'] = perf_counter()-started
        profile['python_network_connections_blocked'] = True
        return profile


def export_metrics(output, raw, calibrated, profile):
    role = 'entrenamiento_200_no_independiente'
    report = {'dataset_role': role, 'generalization_estimate': False,
              'calibration_role': 'fit_on_same_200_training_images',
              'training_metrics': {'raw': safe_metrics(raw), 'calibrated': safe_metrics(calibrated)},
              'final_inference_profile': profile}
    write_json(output / 'metricas_entrenamiento.json', report)
    with (output / 'metricas_entrenamiento.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['dataset_role', 'variant', *METRICS])
        writer.writeheader()
        for variant in ('raw', 'calibrated'):
            writer.writerow({'dataset_role': role, 'variant': variant,
                             **{key: report['training_metrics'][variant].get(key) for key in METRICS}})
    lines = ['# Métricas de ENTRENAMIENTO · 200 imágenes', '',
             'Modelo y calibrador han usado estas imágenes. No estiman el AP del test.', '',
             '| Variante | '+' | '.join(METRICS)+' |', '|---|'+'---:|'*len(METRICS)]
    for variant, values in report['training_metrics'].items():
        lines.append('| '+variant+' | '+' | '.join('—' if values.get(k) is None else f'{values[k]:.4f}' for k in METRICS)+' |')
    lines += ['', f"Tiempo medido en esta GPU para las 200 fotos, incluyendo Python y carga: {profile['wall_seconds_including_python_imports']:.1f} s.",
              'Falta verificar instalación limpia y el hardware del profesor.']
    (output / 'informe_entrenamiento.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return report


def report_and_package(args, metadata, checkpoint, protocol):
    package = args.output / 'team_g3_rfdetr'
    create_package(package, checkpoint, args.code_archive, protocol)
    report_path = args.output / 'estado_entrega.json'
    identity = {'checkpoint_sha256': sha256(checkpoint), 'code_archive_sha256': sha256(args.code_archive),
                'annotations_sha256': metadata['annotations_sha256']}
    if report_path.is_file():
        saved = load_json(report_path)
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError('La entrega existente corresponde a otros pesos o código')
        archive = args.output / 'team_g3.zip'
        if not archive.is_file() or sha256(archive) != saved['zip_sha256']:
            raise ValueError('El ZIP existente ha cambiado; conserva esta salida y usa una nueva')
        print('Informe y ZIP ya completos:', archive, flush=True)
        return saved
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(args.data / 'annotations.json')
    calibrator_path = package / 'weights/calibrador.json'
    # La primera pasada siempre obtiene los scores originales, incluso tras una interrupción.
    if calibrator_path.is_file():
        calibrator_path.unlink()
    print('Pasada 1: predicciones sobre las 200 fotos de entrenamiento, sin calibrador.', flush=True)
    raw_path = args.output / 'predicciones_train_raw.json'
    raw_profile = run_offline(package, args.data, raw_path, args.device)
    predictions, warnings = evaluator.validate(load_json(raw_path), gt)
    raw_metrics = evaluator.evaluate(gt, predictions, metadata['train_ids'], verbose=True)
    calibrator = fit(features(predictions), quality_targets(predictions, gt))
    write_json(calibrator_path, calibrator)
    print('Pasada 2: medición completa del detector final con calibración y red bloqueada.', flush=True)
    final_path = args.output / 'predicciones_train_calibradas.json'
    final_profile = run_offline(package, args.data, final_path, args.device)
    calibrated, final_warnings = evaluator.validate(load_json(final_path), gt)
    calibrated_metrics = evaluator.evaluate(gt, calibrated, metadata['train_ids'], verbose=True)
    peak = final_profile['peak_cuda_reserved_bytes']
    seconds = final_profile['wall_seconds_including_python_imports']
    final_profile.update(images=len(metadata['train_ids']), raw_pass=raw_profile,
                         conservative_seconds_for_same_200=2*seconds,
                         within_estimated_limits=peak is not None and peak <= 5*1024**3 and 2*seconds <= 1200,
                         limitation='T4 y fotos de train. No certifica RTX 2060, test de otro tamaño ni instalación limpia.')
    metrics_report = export_metrics(args.output, raw_metrics, calibrated_metrics, final_profile)
    shutil.copyfile(args.output / 'metricas_entrenamiento.json', package / 'metricas_entrenamiento.json')
    size = sum(path.stat().st_size for path in package.rglob('*') if path.is_file())
    if size > 500_000_000:
        raise ValueError('El paquete supera 500 MB; no se genera la entrega')
    archive_path = args.output / 'team_g3.zip'
    temporary = archive_path.with_suffix('.zip.tmp')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob('*')):
            if path.is_file():
                archive.write(path, 'team_g3/'+path.relative_to(package).as_posix())
    temporary.replace(archive_path)
    result = {**identity, 'training_complete': True, 'training_epoch': 10, 'training_images': 200,
              'validation_images': 0, 'size_bytes_uncompressed': size, 'zip_sha256': sha256(archive_path),
              'zip_name': archive_path.name, 'profile': final_profile,
              'passes_estimated_resource_limits': final_profile['within_estimated_limits'],
              'warnings': warnings+final_warnings, 'training_metrics': metrics_report['training_metrics'],
              'clean_install_verified': False, 'professor_hardware_verified': False}
    write_json(report_path, result)
    print('ZIP y métricas guardados en:', args.output, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'report'))
    for name in ('data', 'output', 'dataset'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--code-archive', type=Path)
    parser.add_argument('--minutes-per-fold', type=float, default=65)
    parser.add_argument('--mixed-crops', action='store_true', help='Entrena con una foto completa y un recorte 3×3 por original')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    args.resolution, args.epochs = 768, 20
    if args.mixed_crops and args.action != 'train':
        parser.error('El informe antiguo solo se aplica al modelo de fotos completas')
    if args.code_archive is None and not args.mixed_crops:
        parser.error('La receta original requiere --code-archive')
    if args.minutes_per_fold <= 0:
        parser.error('El presupuesto debe ser positivo')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('Activa GPU T4 en Colab')
    if args.action == 'train' and args.device != 'cuda':
        parser.error('El entrenamiento completo debe ejecutarse en GPU; CPU solo para pruebas técnicas')
    if importlib.metadata.version('rfdetr') != VERSION:
        parser.error(f'Se requiere rfdetr[train]=={VERSION}')
    metadata = dataset_metadata(args.data)
    if args.mixed_crops:
        metadata['mixed_crops'] = True
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {'version': 1, 'purpose': 'final_training_all_200', 'metadata': metadata,
                'target_epoch': 10, 'scheduler_epochs': 20, 'resolution': 768, 'seed': 42,
                'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__), 'rfdetr': VERSION,
                'minutes_budget': args.minutes_per_fold}
    if args.code_archive is not None:
        protocol['code_archive_sha256'] = sha256(args.code_archive)
    if args.mixed_crops:
        sources = ('analysis/entrenar_final_rfdetr.py', 'analysis/piloto_rfdetr.py',
                   'analysis/recortes_entrenamiento_rfdetr.py', 'src/rfdetr_inference.py')
        protocol['source_sha256'] = {name: sha256(ROOT / name) for name in sources}
    protocol_path = args.output / 'protocolo_final.json'
    if protocol_path.is_file() and load_json(protocol_path) != protocol:
        raise ValueError('Cambió el código, runtime o protocolo: conserva la salida y usa otra carpeta')
    if not protocol_path.is_file():
        if any(args.output.iterdir()):
            raise ValueError('La carpeta nueva de salida debe estar vacía')
        write_json(protocol_path, protocol)
    if args.action == 'train':
        prepare_all_data(args.data, args.dataset, metadata, mixed_crops=args.mixed_crops)
        train_all(args, metadata)
    else:
        marker = args.output / 'training/entrenamiento_completo.json'
        if not marker.is_file():
            raise ValueError('Completa primero la celda de entrenamiento de 10 épocas')
        checkpoint = args.output / 'training/epoch_010.pth'
        if load_json(marker)['checkpoint_sha256'] != sha256(checkpoint):
            raise ValueError('El checkpoint final ha cambiado')
        report_and_package(args, metadata, checkpoint, protocol)


if __name__ == '__main__':
    main()
