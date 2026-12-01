"""Helpers that rebuild the Results docx inside the original file (keeps page setup, styles, fonts)."""
import copy, docx
from docx.shared import Pt, Inches, Emu, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

class B:
    def __init__(self, template):
        self.doc = docx.Document(template); body = self.doc.element.body
        for el in list(body):
            if el.tag != qn('w:sectPr'): body.remove(el)
        self.body = body; self.sect = body.find(qn('w:sectPr'))
    def _add(self, el): self.sect.addprevious(el); return el
    def para(self, runs, align='both', before=None, after=None, keep_next=False, keep_lines=False, size=None, style=None):
        p = self.doc.add_paragraph(style=style); self.sect.addprevious(p._p)
        pf = p.paragraph_format
        if align == 'both': p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif align == 'center': p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == 'left': p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if before is not None: pf.space_before = Pt(before)
        if after is not None: pf.space_after = Pt(after)
        pf.keep_with_next = keep_next; pf.keep_together = keep_lines
        if isinstance(runs, str): runs = [(runs, {})]
        for t, f in runs:
            r = p.add_run(t)
            if f.get('b'): r.bold = True
            if f.get('i'): r.italic = True
            if size or f.get('size'): r.font.size = Pt(f.get('size', size))
            if f.get('mark'):
                rPr = r._r.get_or_add_rPr(); h = OxmlElement('w:highlight'); h.set(qn('w:val'), 'yellow'); rPr.append(h)
            if f.get('color'): r.font.color.rgb = RGBColor.from_string(f['color'])
        return p
    def h1(self, text):
        p = self.doc.add_paragraph(style='Heading 1'); self.sect.addprevious(p._p); p.paragraph_format.keep_with_next = True
        r = p.add_run(text); r.font.color.rgb = RGBColor.from_string('1F3864'); return p
    def body_p(self, runs, **k):
        k.setdefault('after', 7.5); k.setdefault('before', 0); return self.para(runs, **k)
    def caption(self, label, text):
        return self.para([(label + ' ', {'b': True, 'size': 9}), (text, {'size': 9})], before=2.5, after=7.5, keep_lines=True)
    def figure(self, path, width_in):
        p = self.doc.add_paragraph(); self.sect.addprevious(p._p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(path, width=Inches(width_in)); return p
    def table(self, rows, widths, header=True, first_col_shade=False, align_first='left', size=8.5, hl_cells=()):
        t = self.doc.add_table(rows=len(rows), cols=len(widths)); self.sect.addprevious(t._tbl)
        tblPr = t._tbl.tblPr
        for ch in list(tblPr): tblPr.remove(ch)
        tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(sum(widths))); tw.set(qn('w:type'), 'dxa'); tblPr.append(tw)
        lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn('w:gridCol')), widths): gc.set(qn('w:w'), str(w))
        for ri, row in enumerate(rows):
            tr = t.rows[ri]._tr
            trPr = tr.get_or_add_trPr(); cs = OxmlElement('w:cantSplit'); trPr.append(cs)
            if header and ri == 0: th = OxmlElement('w:tblHeader'); trPr.append(th)
            for ci, val in enumerate(row):
                c = t.rows[ri].cells[ci]; tcPr = c._tc.get_or_add_tcPr()
                for ch in list(tcPr): tcPr.remove(ch)
                w = OxmlElement('w:tcW'); w.set(qn('w:w'), str(widths[ci])); w.set(qn('w:type'), 'dxa'); tcPr.append(w)
                bd = OxmlElement('w:tcBorders')
                for s in ('top', 'left', 'bottom', 'right'):
                    e = OxmlElement('w:' + s); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '4'); e.set(qn('w:space'), '0'); e.set(qn('w:color'), '999999'); bd.append(e)
                tcPr.append(bd)
                fill = 'D9E2F3' if (header and ri == 0) else ('F2F2F2' if (first_col_shade and ci % 2 == 0) else None)
                if fill: sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), fill); tcPr.append(sh)
                mar = OxmlElement('w:tcMar')
                for s, v in (('top', 50), ('left', 80), ('bottom', 50), ('right', 80)):
                    e = OxmlElement('w:' + s); e.set(qn('w:w'), str(v)); e.set(qn('w:type'), 'dxa'); mar.append(e)
                tcPr.append(mar)
                p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
                if not first_col_shade or True:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (ci == 0 and align_first == 'left') or first_col_shade else WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(str(val)); r.font.size = Pt(size)
                if header and ri == 0: r.bold = True
                if (ri, ci) in hl_cells:
                    rPr = r._r.get_or_add_rPr(); h = OxmlElement('w:highlight'); h.set(qn('w:val'), 'yellow'); rPr.append(h)
        sp = self.doc.add_paragraph(); self.sect.addprevious(sp._p); sp.paragraph_format.space_after = Pt(0); sp.paragraph_format.space_before = Pt(0)
        for r in sp.runs: r.font.size = Pt(2)
        return t
    def save(self, path): self.doc.save(path)
