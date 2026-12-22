import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

project = "polyqn"
author = "Simone Coniglio"
copyright = "2026, Simone Coniglio"
release = "0.2.0"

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


# An unreachable external inventory (docs.scipy.org timed out on a CI run) must not fail the
# -W build: only the cross-links to that project are lost.
import logging as _logging


class _InventoryUnreachable(_logging.Filter):
    def filter(self, record):
        if str(record.msg).startswith("failed to reach any of the inventories"):
            print("intersphinx (ignored):", record.getMessage().splitlines()[-1])
            return False
        return True


def setup(app):
    _logging.getLogger("sphinx.sphinx.ext.intersphinx").addFilter(_InventoryUnreachable())
