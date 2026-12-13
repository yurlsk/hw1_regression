"""Execute all code cells in a fresh kernel using this Python interpreter."""
import os
import sys
from pathlib import Path
import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec
from nbclient import NotebookClient
ROOT = Path(__file__).resolve().parent

class CurrentPythonKernelManager(KernelManager):
    @property
    def kernel_spec(self):
        return KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                          display_name='Car price homework', language='python')

def main():
    path = ROOT / 'HW1_Regression.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    code_count = sum(c.cell_type == 'code' for c in notebook.cells)
    print(f'Executing {code_count} code cells with {sys.executable}', flush=True)
    def progress(cell, cell_index, **kwargs):
        if cell.cell_type == 'code':
            print(f'Cell {cell_index + 1}/{len(notebook.cells)}: {cell.id}', flush=True)
    client = NotebookClient(notebook, timeout=1200, allow_errors=False,
                            resources={'metadata': {'path': str(ROOT)}},
                            kernel_manager_class=CurrentPythonKernelManager,
                            on_cell_start=progress, record_timing=True)
    try:
        client.execute()
    except Exception:
        failure_path = ROOT / '.verification' / 'failed_execution.ipynb'
        failure_path.parent.mkdir(exist_ok=True)
        nbformat.write(notebook, failure_path)
        print(f'Failed execution saved locally: {failure_path}', flush=True)
        raise
    counts = [c.execution_count for c in notebook.cells if c.cell_type == 'code']
    assert counts == list(range(1, code_count + 1)), counts
    assert not any(o.output_type == 'error' for c in notebook.cells if c.cell_type == 'code' for o in c.outputs)
    for cell in notebook.cells:
        if cell.cell_type == 'code' and ('plt.show()' in cell.source or '= plot_numeric_pairs(' in cell.source):
            if not any('image/png' in output.get('data', {}) for output in cell.outputs):
                raise ValueError(f'No saved plot in cell {cell.id}')
    nbformat.validate(notebook)
    temporary = path.with_suffix('.executed.tmp')
    nbformat.write(notebook, temporary)
    os.replace(temporary, path)
    print(f'PASS: all {code_count} code cells completed; outputs saved.', flush=True)

if __name__ == '__main__':
    main()
