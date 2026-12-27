"""Create the course submission from final reports, explicit team data and checked code.

Personal team data is supplied from a separate local JSON, never hardcoded in
the public code. Raw course data, credentials, weights and fitted models are
excluded. The final archive is a local deliverable, not an automatic upload.
"""
from pathlib import Path
from fractions import Fraction
from xml.sax.saxutils import escape
import argparse
import hashlib
import io
import json
import re
import zipfile

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from pypdf import PdfReader,PdfWriter

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/Slowswingcloud/BUAA_DM_2026'
PARTS=[('任务一：图像无监督聚类','task1/report/task1-report.pdf'),('任务二：图像异常检测','task2/report/task2-report.pdf'),('任务三：时间序列预测','task3/report/task3-report.pdf'),('任务四：无监督疾病判断','task4/report/task4-report.pdf'),('拓展一：跨模态异常检测','extension1/report/extension1-report.pdf')]


def register_fonts():
    regular=Path('C:/Windows/Fonts/simsun.ttc');bold=Path('C:/Windows/Fonts/simhei.ttf')
    if not regular.exists() or not bold.exists():raise RuntimeError('Provide SimSun/SimHei TrueType fonts for Chinese PDF generation')
    pdfmetrics.registerFont(TTFont('CourseSong',str(regular),subfontIndex=0))
    pdfmetrics.registerFont(TTFont('CourseHei',str(bold)))
    pdfmetrics.registerFontFamily('CourseSong',normal='CourseSong',bold='CourseHei',italic='CourseSong',boldItalic='CourseHei')


def styles():
    return {
        'title':ParagraphStyle('Title',fontName='CourseHei',fontSize=19,leading=27,alignment=TA_CENTER,spaceAfter=14),
        'heading':ParagraphStyle('Heading',fontName='CourseHei',fontSize=12,leading=18,spaceBefore=10,spaceAfter=5),
        'body':ParagraphStyle('Body',fontName='CourseSong',fontSize=10.5,leading=15,wordWrap='CJK',spaceAfter=6),
        'small':ParagraphStyle('Small',fontName='CourseSong',fontSize=9,leading=13,wordWrap='CJK',spaceAfter=5),
        'cell':ParagraphStyle('Cell',fontName='CourseSong',fontSize=10,leading=14,wordWrap='CJK')}


def table(rows,widths,s):
    data=[[Paragraph(escape(str(x)),s['cell']) for x in row] for row in rows]
    result=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1)
    result.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eeeeee')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEABOVE',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.black),('LINEBELOW',(0,-1),(-1,-1),.7,colors.black),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    return result


def pdf(path,story):
    doc=SimpleDocTemplate(str(path),pagesize=letter,rightMargin=40,leftMargin=40,topMargin=35,bottomMargin=32)
    doc.build(story)


def eligible_files():
    skipped={'.git','.venv','venv','__pycache__','.pytest_cache','cache','weights','artifacts','build','report-build','qa','clean_rebuild_fixture','deliverables'}
    allowed={'.md','.py','.toml','.json','.jsonl','.csv','.npz','.png','.pdf','.tex','.bib','.sty','.txt','.ipynb','.fd','.sfd'}
    raw={'weather.csv','Cluster.zip','thyroid.zip','Image_Anomaly_Detection.zip','FinanceQA.zip','course-report-template.zip'}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(ROOT)
        if any(part in skipped for part in relative.parts):continue
        if relative.as_posix() in raw or path.name.endswith(('.env','.local.json','.local.env')):continue
        if path.name.startswith('.env'):continue
        if path.suffix not in allowed and path.name not in {'.gitignore','.gitattributes'}:continue
        if path.is_symlink():raise RuntimeError('Source symlinks are not permitted')
        yield path,relative.as_posix()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--team-config',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--commit',required=True);parser.add_argument('--secret-env-file',type=Path);args=parser.parse_args()
    team=json.loads(args.team_config.read_text(encoding='utf-8'))['team']
    assert len(team)==3 and len({t['name'] for t in team})==3
    assert all(re.fullmatch(r'\d{8}',t['student_id']) for t in team)
    assert all(Fraction(t['contribution'])==Fraction(1,3) for t in team)
    assert sum(Fraction(t['contribution']) for t in team)==1
    verification=json.loads((ROOT/'submission_tools/final-verification.json').read_text(encoding='utf-8'))
    assert verification['ready_for_course_packaging'] and verification['tests_passed']==51
    assert re.fullmatch(r'[0-9a-f]{40}',args.commit)
    register_fonts();s=styles();args.output_dir.mkdir(parents=True,exist_ok=True)
    cover=args.output_dir/'cover.pdf';division=args.output_dir/'02_小组分工明细.pdf';report=args.output_dir/'01_课程大作业实现报告.pdf'
    counts=[len(PdfReader(ROOT/path).pages) for _,path in PARTS]
    story=[Paragraph('数据挖掘导论2026课程大作业<br/>实现报告',s['title']),Paragraph('四项必做任务与拓展一 · 最终提交版',s['body'])]
    rows=[['姓名','学号','负责内容']]+[[t['name'],t['student_id'],t['responsibility']] for t in team]
    story.append(table(rows,[65,100,367],s));story.append(Spacer(1,8))
    story.append(Paragraph('报告内容与页码',s['heading']))
    page=2;toc=[['章节','总报告页码']]
    for (title,_),count in zip(PARTS,counts):toc.append([title,f'{page}—{page+count-1}']);page+=count
    story.append(table(toc,[390,142],s));story.append(Spacer(1,8))
    story.append(Paragraph('最终结果概览',s['heading']))
    story.append(Paragraph('任务一聚类ACC=1.0000；任务二两类F1=0.9655/0.8750；任务三MAE/RMSE=1.8394/3.3629 ppm；任务四主孤立森林AUROC/AP=0.9803/0.8120；拓展一宏AUROC/F1=0.9909/0.8793。具体设置、阈值、误差和结论限制见各章节。',s['body']))
    story.append(Paragraph('代码仓库：'+URL,s['small']))
    story.append(Paragraph('对应源码提交：'+args.commit,s['small']))
    story.append(Paragraph('最终修正：严格十分钟窗口，排除24个跨异常验证窗口；任务四对照表、图和逐样本结果统一为已复核版本。',s['small']))
    pdf(cover,story);assert len(PdfReader(cover).pages)==1
    writer=PdfWriter();writer.append(cover,outline_item='封面与目录',import_outline=False)
    for title,path in PARTS:writer.append(ROOT/path,outline_item=title,import_outline=False)
    total=len(writer.pages)
    for i,page in enumerate(writer.pages,1):
        stream=io.BytesIO();c=canvas.Canvas(stream,pagesize=(float(page.mediabox.width),float(page.mediabox.height)))
        c.setFont('CourseSong',8);c.drawRightString(float(page.mediabox.width)-25,12,f'总页码 {i}/{total}');c.save()
        stream.seek(0);page.merge_page(PdfReader(stream).pages[0])
    writer.add_metadata({'/Title':'数据挖掘导论2026课程大作业实现报告','/Author':'、'.join(t['name'] for t in team)})
    with report.open('wb') as f:writer.write(f)
    story=[Paragraph('小组分工明细表',s['title']),Paragraph('数据挖掘导论2026课程大作业 · 四项必做与拓展一',s['body'])]
    rows=[['姓名','学号','实际负责范围','贡献占比']]+[[t['name'],t['student_id'],t['responsibility'],'约33.33%（精确1/3）'] for t in team]
    story.append(table(rows,[58,90,270,114],s));story.append(Spacer(1,16))
    story.append(Paragraph('贡献比例说明',s['heading']))
    story.append(Paragraph('三人贡献比例由团队明确确认为1:1:1。每人精确贡献为1/3，合计100%；表中33.33%为四舍五入显示值，不能将显示舍入误差理解为贡献未分配。',s['body']))
    story.append(Paragraph('职责与验收',s['heading']))
    story.append(Paragraph('张栩涛负责图像聚类和正常样本疾病判断的实现、结果与报告；朱胥锦负责工业图像异常检测和CO2预测的实现、优化与报告；吴本昭负责跨模态异常检测拓展、对照实验及说明。各任务代码、结果与分题报告均纳入总报告和源码交付。',s['body']))
    story.append(Paragraph('本表依据团队此次提供的姓名、学号、负责范围及等额贡献确认生成，覆盖整份课程作业。',s['small']))
    pdf(division,story);assert len(PdfReader(division).pages)==1
    team_lines='\n'.join(f'- {t["name"]}，{t["student_id"]}：{t["responsibility"]}；贡献1/3（约33.33%）。' for t in team)
    readme=f'''# 数据挖掘导论2026课程大作业提交材料

代码仓库：{URL}

本包对应源码：{URL}/tree/{args.commit}

## 提交文件

- `01_课程大作业实现报告.pdf`：四项必做与拓展一，含目录和PDF书签，共{total}页。
- `02_小组分工明细.pdf`：姓名、学号、全作业负责内容及精确等额贡献。
- `03_作业完成清单.md`：逐项对应课程要求和最终验证范围。
- `代码与实验结果.zip`：与仓库相对应的源码、轻量结果、图表和分题报告。
- `SHA256SUMS.json`：上述交付文件的完整性校验值。

## 团队

{team_lines}

三人贡献精确比例1:1:1、总和100%，33.33%仅为显示近似值。

## 环境与运行

解压`代码与实验结果.zip`至单独源码目录，按其中根README和每个task/README分别准备环境。任务一/四的CPU核验环境为Python3.13.5；任务二/三及拓展一参考PyTorch环境为Python3.10.18。精确依赖与运行版本见task3、task4的requirements-reproducible.txt和results/reproducibility.json。

自行准备课程原始数据，数据、密钥、权重、缓存和拟合模型不进入此包。在源码根目录放置Cluster.zip、thyroid.zip、Image_Anomaly_Detection.zip和weather.csv；任务一/四按其README解压或调整配置。重新编译课程模板报告另需course-report-template.zip。各任务入口：

1. 任务一：在task1目录安装项目后，`python -m dm_task1.run --config configs/task1.json`。
2. 任务二：源码根运行`python task2/scripts/optimized/image_optimize.py --data Image_Anomaly_Detection.zip --out runs/image`。
3. 任务三：源码根运行`python task3/scripts/optimized/weather_optimize.py --data weather.csv --out runs/weather`。
4. 任务四：在task4目录安装项目后，`python -m dm_task4.run --config configs/task4.json`。
5. 拓展一：按extension1/README.md恢复默认K3模型；只重放融合分数可运行`python extension1/scripts/replay_evidence_fusion.py --tag reproduction`，不会发起付费API调用。

历史结果保存在明确的history/过程目录；源码中的拓展一旧分工建议仅为历史记录，正式全组分工以本包02文件为准。模型结果的探索性和信息预算限制见总报告。

## 提交

由小组组长在2026-12-27 23:59（北京时间）前提交到课程指定网盘的“数据挖掘导论2026大作业”文件夹。本脚本只制作本地提交包，不代表已向课程网盘投递。
'''
    (args.output_dir/'README.md').write_text(readme,encoding='utf-8')
    checklist='''# 作业完成清单

## 四项必做

- 任务1（1.0—1.3）：形式化描述、图像特征、聚类算法与评价已完成；600图像实际复跑，标签仅作事后评价。
- 任务2（2.0—2.3）：形式化描述、局部特征、异常检测模型与测试评价已完成；102条保存预测与课程标签逐一核对。
- 任务3（3.0—3.3）：形式化描述、训练段标准化、严格12步十分钟窗口、时间划分、预测模型和误差分析已完成；排除24个不连续验证窗口，重新训练初版、四个优化候选及三折滚动验证。
- 任务4（4.0—4.3）：形式化描述、正常样本无监督学习、正常校准阈值及评价已完成；主模型与全部对照采用统一最终复跑版本，附逐样本结果和精确环境。

## 拓展与形式要求

- 选择拓展一，已分析两种模态异同并实现统一正常性框架和对照实验；无需同时完成拓展二。
- 总实现报告覆盖四项必做及拓展一的方法、实验、结果、图表和分析。
- 根README提供代码仓库链接、源码提交、环境和运行入口；源码中各任务有独立README。
- 正式分工PDF含三人姓名、学号、全作业职责及百分比；精确比例1:1:1，总和100%。
- 压缩包按学号、姓名及课程名称命名。

## 最终验证

- 51项代码/协议测试通过（任务1/4为10项，任务2/3为17项，拓展一为24项）。
- 任务1/4完整CPU复跑；任务3修正后完整重训及滚动验证；任务2逐样本标签和指标核对。
- 分题修订PDF及合并PDF经渲染检查；代码、表格、图和报告保持同一最终结果版本。
- 源码及外层ZIP通过CRC、SHA256、密钥与排除项检查；不含原始课程数据、模型权重、缓存或本地密钥。
- 检查证明材料与实现完整性，不将测试通过直接换算为教师评分。
'''
    (args.output_dir/'03_作业完成清单.md').write_text(checklist,encoding='utf-8')
    secret_values=[]
    if args.secret_env_file:
        for line in args.secret_env_file.read_text(encoding='utf-8-sig').splitlines():
            name,sep,value=line.partition('=')
            if sep and name.strip()=='DEEPSEEK_API_KEY':secret_values.append(value.strip().strip('\"\'').encode())
    patterns=[re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}'),re.compile(rb'sk-[A-Za-z0-9]{24,}'),re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')]
    source_zip=args.output_dir/'代码与实验结果.zip';source_manifest=[]
    with zipfile.ZipFile(source_zip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path,name in eligible_files():
            data=path.read_bytes()
            assert not any(v and v in data for v in secret_values),name
            assert not any(p.search(data) for p in patterns),name
            assert len(data)<50*1024*1024,name
            archive.writestr(name,data);source_manifest.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    with zipfile.ZipFile(source_zip) as archive:assert archive.testzip() is None
    files=['01_课程大作业实现报告.pdf','02_小组分工明细.pdf','README.md','03_作业完成清单.md','代码与实验结果.zip']
    sums={name:hashlib.sha256((args.output_dir/name).read_bytes()).hexdigest() for name in files}
    (args.output_dir/'SHA256SUMS.json').write_text(json.dumps(sums,ensure_ascii=False,indent=2),encoding='utf-8')
    basename='_'.join(v for t in team for v in (t['student_id'],t['name']))+'_数据挖掘导论2026课程大作业.zip'
    destination=args.output_dir.parent/basename
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name in files+['SHA256SUMS.json']:archive.write(args.output_dir/name,name)
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        for name,digest in sums.items():assert hashlib.sha256(archive.read(name)).hexdigest()==digest
    receipt={'archive':str(destination),'archive_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'bytes':destination.stat().st_size,'source_commit':args.commit,
             'report_pages':total,'division_pages':1,'source_files':len(source_manifest),'credential_findings':0,'raw_data_and_fitted_weights_included':False,'crc_and_checksums_verified':True,'actual_secret_value_scan_available':bool(secret_values)}
    (args.output_dir.parent/'submission-package-verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output_dir.parent/'source-files-manifest.json').write_text(json.dumps(source_manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
