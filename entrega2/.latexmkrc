# Compilar con:  latexmk main.tex   (siempre XeLaTeX)
# Todos los auxiliares van a build/; al terminar, el PDF se copia junto al .tex.
$pdf_mode = 5;
$bibtex_use = 2;
$out_dir = 'build';
$success_cmd = 'cp build/main.pdf main.pdf';
