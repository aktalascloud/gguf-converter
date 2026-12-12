"""Verify a full Windows release using one synthetic GGUF tensor."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor' / 'hf' / 'gguf-py'))
from gguf import GGUFReader, GGUFWriter


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def run(*args, cwd):
    result = subprocess.run(args, cwd=cwd, capture_output=True, encoding='utf-8', errors='replace', timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return result.stdout


def verify(exe):
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'app', 'portable_build.py',
                    'Launcher.cs', 'dependencies.lock.json', 'vendor', 'tests/check_release.py'], cwd=ROOT, check=True)
    commit = run('git', 'rev-parse', 'HEAD', cwd=ROOT).strip()
    with TemporaryDirectory(prefix='gguf-release-check-') as directory:
        work = Path(directory)
        with ZipFile(exe) as payload:
            for name in ('app/convert.py', 'app/assets/gguf.ico', 'app/assets/gguf.png'):
                assert payload.read(name) == (ROOT / name).read_bytes(), name
            assert payload.read('app/dependencies.lock.json') == (ROOT / 'dependencies.lock.json').read_bytes()
            worker = 'app/capture-runtime/koboldcpp_vulkan.dll'
            with payload.open(worker) as stream:
                capture_sha = file_digest(stream, 'sha256').hexdigest()
            helper = work / 'vulkan-gsq.exe'
            helper.write_bytes(payload.read('app/vulkan/vulkan-gsq.exe'))
        gpu_probe = run(helper, '--probe', cwd=work).splitlines()
        assert gpu_probe, 'Vulkan did not report a device'
        help_text = run(exe, '--cli', '--help', cwd=work)
        assert '--quantization' in help_text and '--mode' in help_text

        tensor = 'blk.0.attn_q.weight'
        rng = np.random.default_rng(24)
        writer = GGUFWriter(work / 'fixture.gguf', 'llama')
        writer.add_tensor(tensor, rng.standard_normal((8, 256), dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
        writer.close()
        run(exe, '--cli', 'fixture.gguf', '-q', 'Q4_0', '-o', 'q4.gguf', cwd=work)
        reader = GGUFReader(work / 'q4.gguf')
        try:
            assert [(item.name, item.tensor_type.name) for item in reader.tensors] == [(tensor, 'Q4_0')]
        finally:
            reader.data._mmap.close()

        np.save(work / 'activations.npy', rng.standard_normal((12, 256), dtype=np.float32))
        manifest = {'format': 'gguf-activation-calibration-v1', 'base': 'q4.gguf', 'reference': None,
                    'targets': {'4': {'tensors': {tensor: 'activations.npy'}}}}
        (work / 'actcal.json').write_text(json.dumps(manifest), encoding='utf-8')
        run(exe, '--cli', 'actcal.json', '-q', 'ACTCAL-Q4', '-o', 'actcal.gguf', cwd=work)
        output_sha = sha256(work / 'q4.gguf')
        assert output_sha == sha256(work / 'actcal.gguf'), 'ACTCAL changed the self-reference GGUF'

    return {'checked_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'source_commit': commit, 'asset': exe.name, 'bytes': exe.stat().st_size, 'sha256': sha256(exe),
            'capture_worker_sha256': capture_sha, 'vulkan_probe': gpu_probe,
            'fixture': {'tensor': tensor, 'shape': [8, 256], 'activation_rows': 12, 'seed': 24},
            'checks': {'embedded_source_icon_and_lock': 'pass', 'cli_help': 'pass', 'cpu_q4_0': 'pass',
                       'vulkan_actcal_self_f32': 'byte-identical'}, 'q4_0_sha256': output_sha}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    print(json.dumps(verify(parser.parse_args().exe.resolve(strict=True)), indent=2))
