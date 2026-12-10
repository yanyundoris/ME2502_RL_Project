# ME2502 Group 41 Presentation

**From System 2 to System 1: Rethinking What RL Adds Beyond SFT in Calibrated Decisions**

Taihua Chen · Yanyun LIU

Group 41 · Presentation Rank 14

## 文件

- [main.tex](main.tex)：13 页 LaTeX Beamer 演示源码。
- [Presentation PDF](../../artifacts/presentations/ME2502_Group_41_Presentation.pdf)：工作包提供的演示文稿。
- [Six_Minute_Presentation_Script.md](Six_Minute_Presentation_Script.md)：六分钟讲稿。
- [Speaker_Notes.md](Speaker_Notes.md)：逐页演讲备注。
- [Backup_QA.md](Backup_QA.md)：问答准备。
- `figures/`：报告图表与学院 logo。

## Overleaf

将本目录中的文件上传到 Overleaf，主文件选择 `main.tex`，编译器选择 pdfLaTeX。

## 本地编译

依赖 Beamer、TikZ、Source Sans Pro（`sourcesanspro`）和 TeX Gyre Pagella 字体。
在本目录执行：

```sh
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error main.tex
```

输出为 `build/main.pdf`。演示采用 16:9 比例，页脚标注课程、组号和展示顺序。
