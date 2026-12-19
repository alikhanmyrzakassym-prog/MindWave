"""Builds a .docx in the exact style of the V8 Note (same template), from a list of blocks.
Blocks: ('title', str) ('subtitle', str) ('h1', str) ('h2', str) ('p', str with **bold** / *italic*)
        ('caption', str) ('table', {'rows': [[...]], 'widths': [dxa...], 'font': 20}) ('figure', (path, width_in))
        ('pagebreak', None)
Usage (as module): build(blocks, template_docx, out_docx)"""
import copy, re
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def _runs(par, text, size=None):
    for tok in re.split(r'(\*\*.+?\*\*|\*[^*]+?\*|\^\{[^}]+\})', text):
        if not tok: continue
        if tok.startswith('^{'):
            r = par.add_run(tok[2:-1]); r.font.superscript = True
        elif tok.startswith('**'):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith('*'):
            r = par.add_run(tok[1:-1]); r.italic = True
        else:
            r = par.add_run(tok)
        if size: r.font.size = Pt(size)


TBLPR = ['tblStyle', 'tblpPr', 'tblOverlap', 'bidiVisual', 'tblStyleRowBandSize', 'tblStyleColBandSize', 'tblW', 'jc',
         'tblCellSpacing', 'tblInd', 'tblBorders', 'shd', 'tblLayout', 'tblCellMar', 'tblLook']
TCPR = ['cnfStyle', 'tcW', 'gridSpan', 'hMerge', 'vMerge', 'tcBorders', 'shd', 'noWrap', 'tcMar', 'textDirection',
        'tcFitText', 'vAlign', 'hideMark']


def _reorder(parent, order):
    kids = list(parent)
    for k in kids: parent.remove(k)
    rank = {qn('w:' + t): i for i, t in enumerate(order)}
    for k in sorted(kids, key=lambda e: rank.get(e.tag, len(order))): parent.append(k)


def _cell(cell, text, bold=False, center=False, size=10, shade=None, width=None, pad=3):
    tcPr = cell._tc.get_or_add_tcPr()
    if width:
        w = tcPr.find(qn('w:tcW'))
        if w is None: w = OxmlElement('w:tcW'); tcPr.append(w)
        w.set(qn('w:type'), 'dxa'); w.set(qn('w:w'), str(width))
    va = OxmlElement('w:vAlign'); va.set(qn('w:val'), 'center'); tcPr.append(va)
    if shade:
        sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), shade); tcPr.append(sh)
    _reorder(tcPr, TCPR)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(pad); p.paragraph_format.space_after = Pt(pad)
    if center: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _runs(p, text, size=size / 2)
    if bold:
        for r in p.runs: r.bold = True


def build(blocks, template, out):
    doc = Document(template)
    body = doc.element.body
    for el in list(body):
        if el.tag != qn('w:sectPr'):
            body.remove(el)
    for idx, (kind, val) in enumerate(blocks):
        nxt = blocks[idx + 1][0] if idx + 1 < len(blocks) else None
        if kind == 'title': doc.add_paragraph(val, style='Title')
        elif kind == 'subtitle': doc.add_paragraph(val, style='Subtitle')
        elif kind == 'h1': doc.add_paragraph(val, style='Heading 1')
        elif kind == 'h2': doc.add_paragraph(val, style='Heading 2')
        elif kind == 'p':
            par = doc.add_paragraph(style='Normal'); _runs(par, val)
        elif kind == 'caption':
            par = doc.add_paragraph(style='Caption'); _runs(par, val)
            if nxt in ('table', 'figure'): par.paragraph_format.keep_with_next = True
        elif kind == 'figure':
            path, width = val
            par = doc.add_paragraph(style='Normal'); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_with_next = True
            par.add_run().add_picture(str(path), width=Inches(width))
        elif kind == 'box':
            title, paras = val
            t = doc.add_table(rows=1, cols=1)
            t.style = doc.styles['Table Grid']
            tblPr = t._tbl.tblPr
            jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'center'); tblPr.append(jc)
            _reorder(tblPr, TBLPR)
            cell = t.rows[0].cells[0]
            tcPr = cell._tc.get_or_add_tcPr()
            w = tcPr.find(qn('w:tcW'))
            if w is None: w = OxmlElement('w:tcW'); tcPr.append(w)
            w.set(qn('w:type'), 'dxa'); w.set(qn('w:w'), '9400')
            sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), 'F2F5FA'); tcPr.append(sh)
            _reorder(tcPr, TCPR)
            p0 = cell.paragraphs[0]; r0 = p0.add_run(title); r0.bold = True
            p0.paragraph_format.space_before = Pt(4); p0.paragraph_format.space_after = Pt(3)
            for txt in paras:
                pp = cell.add_paragraph(); _runs(pp, txt)
                pp.paragraph_format.space_after = Pt(3); pp.paragraph_format.left_indent = Pt(4)
            doc.add_paragraph(style='Normal').paragraph_format.space_after = Pt(2)
        elif kind == 'pagebreak':
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif kind == 'table':
            rows, widths, size = val['rows'], val['widths'], val.get('font', 20)
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = doc.styles['Table Grid']
            tblPr = t._tbl.tblPr
            jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'center'); tblPr.append(jc)
            lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
            _reorder(tblPr, TBLPR)
            grid = t._tbl.tblGrid
            for gc, w in zip(grid.findall(qn('w:gridCol')), widths): gc.set(qn('w:w'), str(w))
            for i, row in enumerate(rows):
                tr = t.rows[i]._tr; trPr = tr.get_or_add_trPr()
                trPr.append(OxmlElement('w:cantSplit'))
                if i == 0: trPr.append(OxmlElement('w:tblHeader'))
                for j, txt in enumerate(row):
                    _cell(t.rows[i].cells[j], str(txt), bold=(i == 0), center=(j > 0 or i == 0 and j > 0),
                          size=size, shade='E7E7E7' if i == 0 else None, width=widths[j], pad=val.get('pad', 3))
                    if i < len(rows) - 1 and val.get('keep', True):
                        for cp in t.rows[i].cells[j].paragraphs: cp.paragraph_format.keep_with_next = True
            doc.add_paragraph(style='Normal').paragraph_format.space_after = Pt(2)
        else:
            raise ValueError(kind)
    titles = [v for k, v in blocks if k == 'title']
    doc.core_properties.title = titles[0] if titles else ''
    doc.core_properties.author = 'Alikhan Myrzakassym'
    z = doc.settings.element.find(qn('w:zoom'))
    if z is not None and z.get(qn('w:percent')) is None: z.set(qn('w:percent'), '100')
    doc.save(out)
    return out
