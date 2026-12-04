"""
Section splitting for science-of-science projects. One canonical vocabulary (taxonomy.py), several parsers:

    jats.parse      JATS XML          best: real tags, typed back matter, structured funding/references
    tei.parse       GROBID TEI        from PDFs through a GROBID server (tei.grobid_pdf)
    pdf.parse       PyMuPDF           fallback without GROBID: font / layout / numbering cues
    html.parse      HTML pages        trafilatura main content, else BeautifulSoup headings
    legacy.parse    old section JSON  from earlier harvesters

split.run(...) picks, for each work, the best parser its files allow and writes four tables:
documents, sections, references, objects (see split.py).
"""
