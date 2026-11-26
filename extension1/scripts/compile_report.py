"""Compile the provided course template on Windows without latexmk/Perl."""
import os
import argparse
from pathlib import Path
import shutil
import subprocess
from common import BASE,save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--document',choices=['extension1-report','division-of-work'],default='extension1-report')
    args=parser.parse_args();stem=args.document
    cwd=BASE/'report'/'latex'
    build=cwd/'build'
    build.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for key,paths in {'TEXINPUTS':[cwd/'styles',cwd/'fonts'],
                      'BIBINPUTS':[cwd/'bib'],'BSTINPUTS':[cwd/'bib'],
                      'TFMFONTS':[cwd/'fonts'],'VFFONTS':[cwd/'fonts']}.items():
        env[key]=os.pathsep.join(map(str,paths))+os.pathsep+env.get(key,'')
    for key,folder in [('TEXMFVAR','texmf-var'),('TEXMFCONFIG','texmf-config')]:
        target=build/folder
        target.mkdir(parents=True,exist_ok=True)
        env[key]=str(target)
    executable=shutil.which('pdflatex')
    if not executable:
        raise RuntimeError('pdfLaTeX is required')
    bibtex=Path(executable).parent/('bibtex.exe' if os.name=='nt' else 'bibtex')
    latex=[executable,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error',
           '-output-directory=build',stem+'.tex']
    steps=[latex,[str(bibtex),'build/'+stem],latex,latex] if stem=='extension1-report' else [latex,latex]
    for i,cmd in enumerate(steps,1):
        result=subprocess.run(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (build/f'{stem}_compile_step{i}.log').write_bytes(result.stdout)
        decoded=result.stdout.decode('utf-8',errors='replace')
        print(f'Step {i}: exit {result.returncode}',flush=True)
        if result.returncode:
            print('\n'.join(decoded.splitlines()[-28:]),flush=True)
            raise SystemExit(result.returncode)
    log=(build/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
    warnings=[line for line in log.splitlines() if 'Overfull' in line or 'undefined' in line.lower() or 'Missing character' in line]
    destination=BASE/'report'/(stem+'.pdf')
    shutil.copyfile(build/(stem+'.pdf'),destination)
    save_json(BASE/'results'/('pdf_build.json' if stem=='extension1-report' else 'division_pdf_build.json'),{'pdf':str(destination),'compiler':executable,'warnings':warnings,
                  'template':'provided course-report-template.zip styles, fonts and bibliography style',
                  'method':'pdfLaTeX + BibTeX + two pdfLaTeX passes; no shell escape' if stem=='extension1-report' else 'two pdfLaTeX passes; no shell escape'})
    print(str(destination),flush=True)
    print('Layout/character warnings:',warnings,flush=True)


if __name__=='__main__':
    main()
