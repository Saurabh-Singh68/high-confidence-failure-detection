from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import shutil

root = Path(__file__).resolve().parent
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def run():
    for line in (root/'manifest.sha256').read_text().splitlines():
        expected, relative = line.split('  ', 1)
        assert sha(root/relative) == expected, relative
    print('Archive integrity checked.')
    # Replay uses a temporary directory, preserving the submission outputs.
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for phase in ['phase6', 'phase7']:
            shutil.copytree(root/'work'/phase, temp/phase)
        subprocess.run([sys.executable, str(temp/'phase6'/'replay.py')], check=True)
        subprocess.run([sys.executable, str(temp/'phase7'/'evaluate.py')], check=True)
        for name in ['scores.csv','macro.csv','paired.csv','mask_exclusions.csv','asrs_groups.csv']:
            assert sha(temp/'phase7'/name) == sha(root/'work'/'phase7'/name), name
        print('Phase 7: all five regenerated tables match.')
    print('Verified both external experiment and supplementary comparison.')

if __name__ == '__main__':
    run()
