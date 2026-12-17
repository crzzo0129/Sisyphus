"""Print a reproducible training command or run it with its dependencies."""
from pathlib import Path
import argparse,json,shlex,subprocess,sys

def names():
    return json.loads(Path(__file__).with_name('recipes.json').read_text(encoding='utf8'))

def depends(opts):
    for arg in ('--init','--mentor'):
        if arg in opts:
            yield arg,Path(opts[opts.index(arg)+1])

def sequence(menu,key):
    """Topological order even when the mentor and initial actor differ."""
    done=set()
    def visit(name,via):
        if name in done:return
        if name in via:raise ValueError('Circular recipe dependency '+name)
        for _,path in depends(shlex.split(menu[name])):
            if len(path.parts)!=3 or path.parts[0]!='runs':raise ValueError(str(path))
            yield from visit(path.parts[1],via|{name})
        done.add(name)
        yield name
    yield from visit(key,set())

def main():
    menu=names()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('recipe',choices=menu)
    ap.add_argument('--run',action='store_true',help='Execute the listed commands')
    ap.add_argument('--parents',action='store_true',help='Include earlier training stages in dependency order')
    p=ap.parse_args()
    order=list(sequence(menu,p.recipe)) if p.parents else [p.recipe]
    for name in order:
        opts=shlex.split(menu[name])
        out='runs/'+name
        cmd=[sys.executable,'-m','stone.train','--resume','--out',out,*opts]
        print(shlex.join(cmd),flush=True)
        if not p.run:continue
        for arg,path in depends(opts):
            if arg=='--init' and (Path(out)/'last.pt').is_file():continue
            if not path.is_file():ap.error('Missing '+str(path)+' (see --parents)')
        course=opts[opts.index('--motion')+1]
        if course in ('ramp16','pause18','summit17','summit18','relay17','sharp18','soft17','heavy35','sprint19','tower19'):
            subprocess.run([sys.executable,'-m','stone.test_course','--name',course,'--gpu','64'],check=True)
        if '--balance-gain' in opts or '--servo-gain' in opts:
            asset=Path(__file__).with_name('gain_'+course+'.npz')
            if not asset.exists():
                script=asset.parents[1]/'brace'/'pivot'/'gain_map.py'
                subprocess.run([sys.executable,str(script),course],check=True)
        subprocess.run(cmd,check=True)

if __name__=='__main__':main()
