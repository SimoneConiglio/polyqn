import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

project = "polyqn"
author = "Simone Coniglio"
copyright = "2026, Simone Coniglio"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
html_theme = "furo"
html_baseurl = "https://simoneconiglio.github.io/polyqn/"
html_static_path = ["_static"]
html_title = "polyqn"
