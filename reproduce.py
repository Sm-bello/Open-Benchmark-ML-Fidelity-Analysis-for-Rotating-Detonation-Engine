"""Verify the canonical archive and reproduce full leave-one-condition-out scores."""
import hashlib
import sys
from pathlib import Path
from CFD_Simulations.rde_benchmarks import report

if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: python reproduce.py spatial_fields_fixed.npz')
    path = Path(sys.argv[1])
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != 'f98fc5ef8ad53b8ac7731c38de66a00a23f66dd5181d9ccc4b4118bb6e15ae81':
        sys.exit('Unexpected archive SHA-256; refusing unverified rows')
    report(path, real_only=12)
