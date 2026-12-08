# Build on 64-bit Windows with Python 3.12 and the project's dependencies installed.
from importlib.metadata import distributions
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, copy_metadata


root = Path(SPECPATH).resolve().parent
datas = [
    (str(root / 'checkpoints' / 'best_model.pt'), 'checkpoints'),
    (str(root / 'class_map.json'), '.'),
    (str(root / 'mapping_engine' / 'configs' / '*.json'), 'mapping_engine/configs'),
]
datas += collect_data_files('mediapipe', includes=['**/*.binarypb', '**/*.tflite', '**/*.txt'])
datas += copy_metadata('torch')

# Preserve the third-party licence notices distributed with the runtime wheels.
for distribution in distributions(path=[str(Path(sys.prefix) / 'Lib' / 'site-packages')]):
    for file in distribution.files or ():
        if any(part.endswith('.dist-info') for part in file.parts) and file.name.upper().startswith(
            ('LICENSE', 'NOTICE', 'COPYING', 'COPYRIGHT')
        ):
            source = distribution.locate_file(file)
            if source.is_file():
                dist_name = distribution.metadata['Name']
                parent = 'third-party-licenses/' + dist_name + ('/licenses' if 'licenses' in file.parts else '')
                datas.append((str(source), parent))

analysis = Analysis(
    [str(root / 'tools' / 'windows_release_entry.py')],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=['pyttsx3.drivers.sapi5'],
    excludes=['jax', 'jaxlib', 'IPython', 'notebook', 'pytest', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'],
)
archive = PYZ(analysis.pure)
app = EXE(
    archive, analysis.scripts, [], exclude_binaries=True, name='FORM',
    debug=False, strip=False, upx=False, console=False, icon='NONE',
)
release = COLLECT(app, analysis.binaries, analysis.datas, strip=False, upx=False, name='FORM')
