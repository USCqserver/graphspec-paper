"""Execute each public notebook in a fresh Python process and save its outputs.

Uses IPython's cell runner and inline plotting without opening kernel ports.
This also supports validation on machines where local kernel sockets are blocked.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def execute(path):
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support
    import matplotlib
    matplotlib.use('module://matplotlib_inline.backend_inline')
    shell=InteractiveShell.instance()
    configure_inline_support(shell,'module://matplotlib_inline.backend_inline')
    nb=nbformat.read(path,as_version=4)
    os.chdir(path.parent)
    count=0
    for cell in nb.cells:
        if cell.cell_type!='code': continue
        count+=1
        cell.outputs=[]
        with capture_output() as captured:
            result=shell.run_cell(cell.source,store_history=True)
            shell.events.trigger('post_execute')
        cell.execution_count=count
        if captured.stdout: cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
        if captured.stderr: cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
        if result.error_before_exec or result.error_in_exec:
            error=result.error_before_exec or result.error_in_exec
            raise RuntimeError(f'{path.name}, code cell {count}: {error}') from error
    nbformat.validate(nb)
    nbformat.write(nb,path)
    print(f'Passed {path.name}: {count} code cells')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--single',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.single:
        execute(args.single.resolve())
    else:
        env=os.environ.copy()
        cache=ROOT/'.cache/matplotlib';cache.mkdir(parents=True,exist_ok=True)
        env['MPLCONFIGDIR']=str(cache)
        env['IPYTHONDIR']=str(ROOT/'.cache/ipython')
        for path in sorted((ROOT/'notebooks').glob('0[123]_*.ipynb')):
            subprocess.run([sys.executable,__file__,'--single',str(path)],check=True,env=env)

if __name__=='__main__': main()
