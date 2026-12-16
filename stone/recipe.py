"""One named training recipe per invocation. Run from the repository root."""
from pathlib import Path
import argparse,json,shlex,subprocess,sys

def names():
    return json.loads(Path(__file__).with_name('recipes.json').read_text(encoding='utf8'))

def main():
    menu=names()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('recipe',choices=menu)
    ap.add_argument('--run',action='store_true',help='Launch exactly one training process')
    p=ap.parse_args()
    opts=shlex.split(menu[p.recipe])
    out='runs/'+p.recipe
    cmd=[sys.executable,'-m','stone.train','--resume','--out',out,*opts]
    print(shlex.join(cmd),flush=True)
    if not p.run:return
    if '--init' in opts and not (Path(out)/'last.pt').exists():
        parent=Path(opts[opts.index('--init')+1])
        if not parent.is_file():
            ap.error('Train the parent recipe until this checkpoint exists: '+str(parent))
    course=opts[opts.index('--motion')+1]
    if course in ('ramp16','pause18'):
        subprocess.run([sys.executable,'-m','stone.test_course','--name',course,'--gpu','64'],check=True)
    subprocess.run(cmd,check=True)

if __name__=='__main__':main()
