"""Compile task3/4 reports using the supplied course template without shell escape."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--template',type=Path,required=True);parser.add_argument('--build-root',type=Path,required=True);parser.add_argument('--tasks',nargs='+',choices=['task3','task4'],default=['task3','task4']);args=parser.parse_args()
    executable=shutil.which('pdflatex')
    if not executable:
        candidate=Path('D:/LaTex/texlive/2023/bin/windows/pdflatex.exe')
        if candidate.exists():executable=str(candidate)
    if not executable:raise RuntimeError('Install pdfLaTeX and put it on PATH')
    record=args.build_root/'pdf-build.json'
    outputs=[r for r in json.loads(record.read_text(encoding='utf-8')) if r['task'] not in args.tasks] if record.exists() else []
    for task in args.tasks:
        project=args.build_root.resolve()/task;project.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(args.template) as archive:
            for name in archive.namelist():
                if name.endswith('/') or not name.startswith(('styles/','fonts/','bib/')):continue
                destination=(project/name).resolve();assert destination.is_relative_to(project)
                destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(archive.read(name))
        shutil.copytree(ROOT/'task2-3-shared/report/latex',project,dirs_exist_ok=True)
        if task=='task4':
            shutil.copyfile(ROOT/'task4/report/latex/task4-report.tex',project/'task4-report.tex')
            shutil.copytree(ROOT/'task4/report/figures',project/'figures',dirs_exist_ok=True)
        build=project/'build';build.mkdir(exist_ok=True);env=os.environ.copy()
        for key,paths in {'TEXINPUTS':[project/'styles',project/'fonts'],'BIBINPUTS':[project/'bib'],'BSTINPUTS':[project/'bib'],'TFMFONTS':[project/'fonts'],'VFFONTS':[project/'fonts']}.items():env[key]=os.pathsep.join(map(str,paths))+os.pathsep+env.get(key,'')
        for key,name in [('TEXMFVAR','texmf-var'),('TEXMFCONFIG','texmf-config')]:
            directory=build/name;directory.mkdir(exist_ok=True);env[key]=str(directory)
        stem=task+'-report';latex=[executable,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory=build',stem+'.tex']
        bibtex=str(Path(executable).parent/('bibtex.exe' if os.name=='nt' else 'bibtex'))
        steps=[latex,[bibtex,'build/'+stem],latex,latex] if task=='task3' else [latex,latex,latex]
        for i,command in enumerate(steps,1):
            result=subprocess.run(command,cwd=project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            (build/f'compile-{i}.txt').write_bytes(result.stdout)
            if result.returncode:
                print(result.stdout.decode('utf-8',errors='replace')[-6000:]);raise RuntimeError(f'{task} compilation failed')
        log=(build/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
        warnings=[line for line in log.splitlines() if 'Overfull' in line or 'Missing character' in line or 'undefined' in line.lower()]
        destination=ROOT/task/'report'/(stem+'.pdf');shutil.copyfile(build/(stem+'.pdf'),destination)
        outputs.append({'task':task,'pdf':str(destination),'warnings':warnings})
        print(json.dumps(outputs[-1],ensure_ascii=False),flush=True)
    (args.build_root/'pdf-build.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
