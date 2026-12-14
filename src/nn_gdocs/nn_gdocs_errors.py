"""Typed semantic exceptions for nn-gdocs CLI exit-code mapping (NN How to Write a Tool §3).

Each exception subclasses the standard Python exception type it replaces so existing
library and MCP callers catching ``ValueError``, ``RuntimeError``, or ``PermissionError``
keep working unchanged, while ``nn_gdocs__cli`` maps them deterministically to exit 1
(clean refusal / target not found / conflict) vs. exit 2 (usage / config / API / crash).
"""

from __future__ import annotations

import sys


class TargetNotFoundError(ValueError):
    """A requested tab, text span, occurrence, or section heading was not found (exit 1)."""


class ApiNotFoundError(RuntimeError):
    """Google Docs or Drive API returned HTTP 404 for the requested resource (exit 1)."""


class ApiPreconditionError(RuntimeError):
    """Google refused a request with FAILED_PRECONDITION for a reason other than a stale revision (exit 2)."""


class DocFullError(RuntimeError):
    """Google refused an append to a doc that is at its size limit (exit 2)."""


class EntriesArchiveError(RuntimeError):
    """Archiving a coordination doc's entries stopped before it finished; a rerun resumes it (exit 2)."""


class RevisionConflictError(ValueError):
    """An expected_revision_id guard failed because the document changed (exit 1)."""


class SoleEditorRefusedError(PermissionError):
    """A destructive full-body overwrite was refused because another account edited the doc (exit 1)."""


class SuggestionAcceptRefusedError(PermissionError):
    """An accept was refused: a #suggest doc, a suggestion not pending, or one not made by an agent account (exit 1)."""


class RenameRefusedError(PermissionError):
    """A rename was refused: wrong current title, a trashed file, or Drive denies the rename (exit 1)."""


class ExportTargetExistsError(FileExistsError):
    """Export target already exists and overwrite=False was requested (exit 1)."""


if __name__ == "__main__":
    sys.stderr.write("nn-gdocs: Run the CLI instead: nn-gdocs --help\n")
    sys.exit(2)
