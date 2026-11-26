"""Author the separate course division-of-work PDF as a clearly marked proposal."""
from common import BASE


def main():
    body=r'''\documentclass[sigconf,nonacm,screen]{acmart}
\usepackage{styles/course-report}
\title{拓展一：三人分工说明（建议版）}
\author{吴本昭\quad 张栩涛\quad 朱胥锦}
\affiliation{\institution{数据挖掘导论2026课程项目}\city{跨模态异常检测}}
\renewcommand{\shortauthors}{吴本昭、张栩涛、朱胥锦}
\makeatletter\def\@ACM@checkaffil{}\makeatother
\begin{abstract}
本文件按照三人团队给出职责、交付物和共同验收建议，仅覆盖拓展一。
成员姓名由团队提供，按吴本昭、张栩涛、朱胥锦的顺序安排职责。
学号暂未提供。本文件为分工建议，不是已核实的个人贡献声明，正式提交前请由三人核对实际完成情况。
\end{abstract}
\begin{document}\maketitle
\section{吴本昭：图像与视觉表征}
\textbf{姓名：吴本昭；学号：待补充。}

负责图像数据审计、固定特征提取、正常近邻记忆库、WRN与DINOv2融合及原始图像推理。
说明局部缺陷与整体姿态变化的区别，并核对同一正常参考预算下的比较。

\textbf{建议交付物：}两个图像域的复现结果、特征与权重来源、原始输入推理演示、误报和漏报案例说明。
区分开发选择的默认方案与官方测试中较高分的探索候选。

\section{张栩涛：表格与统一校准}
\textbf{姓名：张栩涛；学号：待补充。}

负责六维表格数据审计、重复记录分组、正常近邻和密度模型、训练来源合成异常、跨折校准与全conformal消融。
解释为何两种模态可以共享正常性原则，而不需要虚构图像与病人记录的配对。

\textbf{建议交付物：}表格混淆矩阵、不同划分的稳定性、五折有限分辨率失败解释、误报与召回的取舍。
不得把脱敏特征数值解释成未知临床指标，也不把正常尾部p值当成患病概率。

\section{朱胥锦：前沿对照与报告}
\textbf{姓名：朱胥锦；学号：待补充。}

负责方法来源、API提示和正常参考协议、全局费用账本、样本ID对齐、配对区间、报告与README。
核对不同参考数量、训练异常标签、表征尺度与验证方式带来的比较限制。

\textbf{建议交付物：}报告PDF、过程文档、API与专用模型对照、复现说明、待提交仓库内容及课程提交清单。
密钥、本地环境、原始数据、权重和缓存按忽略规则处理；外部仓库由团队确认后发布。

\section{共同验收与交叉复核}
三人共同确认：两种模态均能运行；官方2035个测试样本完整覆盖；测试标签未用于选配置；默认方案和探索候选分开报告；
代码、冻结配置、样本级结果与报告一致。吴本昭复核表格输入与指标，张栩涛复核参考预算和统计区间，朱胥锦复核图像划分与推理演示。

\textbf{当前技术基线：}固定三折共享近邻的宏 AUROC 为 0.9909，宏 F1 为 0.8793；
实测四参考图 DeepSeek 的对应值为 0.9834 和 0.8040。
这支持本题上的任务检测性能比较，不能表述为对所有最新前沿模型的普遍SOTA结论。

\section{正式提交前填写}
学号（如课程要求）；最终实际分工与贡献说明；可访问的代码仓库链接。
目前的建议职责不等于三人均已完成对应工作。课程还要求四项必做任务，本文件仅说明拓展一，不替代其他任务的交付。
\end{document}
'''
    destination=BASE/'report'/'latex'/'division-of-work.tex'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(body,encoding='utf-8')
    print(destination,flush=True)


if __name__=='__main__':main()
