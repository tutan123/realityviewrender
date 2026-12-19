"""Resolve the trusted author checkout without importing the GPU stack."""
import sys
from pathlib import Path


def upstream(root):
    root=root.resolve()
    if not (root/'driverender/configs/driverender.yaml').is_file():
        raise ValueError('Expected the official repository root with driverender/ and realityview/')
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    import driverender
    import realityview
    for module in (driverender,realityview):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f'Already imported {module.__name__} from another checkout')
