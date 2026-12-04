"""Google Docs API v1 + Drive API v3 client with native Suggested Edits and anchored comments."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from nn_gdocs.auth import load_credentials, resolve_account
from nn_gdocs.text_index import (
    TextRange,
    body_end_index,
    find_text_range,
    render_document_markdown,
)

DOCS_API = "https://docs.googleapis.com/v1/documents"
DRIVE_API = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files"
USERINFO_API = "https://www.googleapis.com/oauth2/v2/userinfo"

_DOC_URL_RE = re.compile(r"/document/d/([A-Za-z0-9_-]+)")
_FOLDER_URL_RE = re.compile(r"/folders/([A-Za-z0-9_-]+)")

WriteMode = Literal["EDIT", "SUGGEST"]


def extract_doc_id(doc_id_or_url: str) -> str:
    """Accept either a bare Google Doc ID or a docs.google.com URL."""
    m = _DOC_URL_RE.search(doc_id_or_url)
    return m.group(1) if m else doc_id_or_url.strip()


def extract_folder_id(folder_id_or_url: str) -> str:
    """Accept either a bare Drive folder ID or a drive.google.com/drive/folders/... URL."""
    m = _FOLDER_URL_RE.search(folder_id_or_url)
    return m.group(1) if m else folder_id_or_url.strip()


def doc_url(doc_id: str) -> str:
    return f"https://docs.google.com/document/d/{doc_id}/edit"


class WriteResult(BaseModel):
    document_id: str
    url: str
    write_mode: str
    revision_id: str | None = None
    comment_update_state: str | None = None
    replies: list[dict[str, Any]] = []


def build_replace_requests(
    target: TextRange,
    replacement: str,
    *,
    write_mode: WriteMode,
    required_revision_id: str | None = None,
) -> dict[str, Any]:
    """Build an atomic batchUpdate payload that works cleanly in both EDIT and SUGGEST mode.

    Inserting at ``end_index`` first keeps ``[start_index, end_index)`` valid
    for the subsequent ``deleteContentRange`` in both EDIT and SUGGEST modes.
    """
    insert_loc: dict[str, Any] = {"index": target.end_index}
    if target.tab_id:
        insert_loc["tabId"] = target.tab_id

    requests: list[dict[str, Any]] = []
    if replacement:
        requests.append({"insertText": {"location": insert_loc, "text": replacement}})
    requests.append({"deleteContentRange": {"range": target.to_api_range()}})

    write_control: dict[str, Any] = {"writeMode": write_mode}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id
    return {"requests": requests, "writeControl": write_control}


def build_insert_after_requests(
    anchor: TextRange,
    text: str,
    *,
    write_mode: WriteMode,
    required_revision_id: str | None = None,
) -> dict[str, Any]:
    """Build a batchUpdate payload inserting ``text`` immediately after ``anchor``."""
    loc: dict[str, Any] = {"index": anchor.end_index}
    if anchor.tab_id:
        loc["tabId"] = anchor.tab_id
    write_control: dict[str, Any] = {"writeMode": write_mode}
    if required_revision_id:
        write_control["requiredRevisionId"] = required_revision_id
    return {
        "requests": [{"insertText": {"location": loc, "text": text}}],
        "writeControl": write_control,
    }


def build_insert_comment_requests(
    anchor: TextRange,
    content: str,
    *,
    assignee_email: str | None = None,
) -> dict[str, Any]:
    """Build a native Google Docs API v1 InsertCommentRequest payload."""
    req: dict[str, Any] = {
        "content": content,
        "range": anchor.to_api_range(),
    }
    if assignee_email:
        req["assigneeEmailAddress"] = assignee_email
    return {"requests": [{"insertComment": req}]}


def build_reply_comment_requests(
    comment_id: str,
    content: str,
    *,
    action: Literal["RESOLVE", "REOPEN"] | None = None,
    assignee_email: str | None = None,
) -> dict[str, Any]:
    """Build a native Google Docs API v1 AddCommentReplyRequest payload."""
    post: dict[str, Any] = {"content": content}
    if action:
        post["commentAction"] = action
    if assignee_email:
        post["assigneeEmail"] = assignee_email
    return {
        "requests": [
            {
                "addCommentReply": {
                    "commentId": comment_id,
                    "post": post,
                }
            }
        ]
    }


def build_link_requests(target: TextRange, url: str) -> dict[str, Any]:
    """Build a batchUpdate payload turning ``target`` into a clickable hyperlink."""
    return {
        "requests": [
            {
                "updateTextStyle": {
                    "range": target.to_api_range(),
                    "textStyle": {"link": {"url": url}},
                    "fields": "link",
                }
            }
        ],
        "writeControl": {"writeMode": "EDIT"},
    }


class GoogleDocsClient:
    """HTTP client for Google Docs v1 + Drive v3 authenticated as one named agent."""

    def __init__(
        self,
        account: str | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.account = resolve_account(account)
        self._creds = load_credentials(self.account)
        self._http = http_client or httpx.Client(timeout=30.0)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._creds.token}"}

    def _request(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        resp = self._http.request(method, url, headers=headers, **kwargs)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Google API {method} {url} failed ({resp.status_code}): {resp.text}"
            )
        return resp.json() if resp.content else {}

    def _request_text(self, method: str, url: str, **kwargs: Any) -> str:
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        resp = self._http.request(method, url, headers=headers, **kwargs)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Google API {method} {url} failed ({resp.status_code}): {resp.text}"
            )
        return resp.text

    def export_markdown(
        self,
        doc_id_or_url: str,
        *,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Export a native Google Doc directly to Markdown via Drive API v3."""
        doc_id = extract_doc_id(doc_id_or_url)
        markdown = self._request_text(
            "GET",
            f"{DRIVE_API}/{doc_id}/export",
            params={"mimeType": "text/markdown"},
        )
        result: dict[str, Any] = {
            "document_id": doc_id,
            "url": doc_url(doc_id),
            "bytes": len(markdown.encode()),
        }
        if output_path is not None:
            dest = Path(output_path).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(markdown, encoding="utf-8")
            result["output_path"] = str(dest)
        else:
            result["markdown"] = markdown
        return result

    def whoami(self) -> dict[str, Any]:
        """Return the authenticated Google email and profile for this account."""
        info = self._request("GET", USERINFO_API)
        return {"account": self.account, "email": info.get("email"), "name": info.get("name")}

    def list_folder(self, folder_id_or_url: str, *, page_size: int = 50) -> list[dict[str, Any]]:
        """List non-trashed files inside a shared Google Drive folder."""
        folder_id = extract_folder_id(folder_id_or_url)
        data = self._request(
            "GET",
            DRIVE_API,
            params={
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "files(id,name,mimeType,modifiedTime,webViewLink)",
                "orderBy": "modifiedTime desc",
                "pageSize": page_size,
            },
        )
        return data.get("files", [])

    def get_raw_doc(
        self,
        doc_id_or_url: str,
        *,
        include_comments: bool = True,
    ) -> dict[str, Any]:
        """Fetch raw Google Doc JSON including tabs, inline suggestions, and comments."""
        doc_id = extract_doc_id(doc_id_or_url)
        params: dict[str, str] = {
            "suggestionsViewMode": "SUGGESTIONS_INLINE",
            "includeTabsContent": "true",
        }
        if include_comments:
            params["commentsViewMode"] = "COMMENTS_VIEW_MODE_INCLUDED"
        return self._request("GET", f"{DOCS_API}/{doc_id}", params=params)

    def read_doc(self, doc_id_or_url: str, *, tab_id: str | None = None) -> dict[str, Any]:
        """Read a Google Doc and return text, inline suggestions, links, and comments."""
        raw = self.get_raw_doc(doc_id_or_url, include_comments=True)
        out = render_document_markdown(raw, tab_id=tab_id)
        out["url"] = doc_url(str(out["document_id"]))
        return out

    def create_doc(
        self,
        title: str,
        *,
        folder_id_or_url: str | None = None,
        markdown: str | None = None,
    ) -> dict[str, Any]:
        """Create a Google Doc (optionally inside a shared folder and seeded from Markdown)."""
        metadata: dict[str, Any] = {
            "name": title,
            "mimeType": "application/vnd.google-apps.document",
        }
        if folder_id_or_url:
            metadata["parents"] = [extract_folder_id(folder_id_or_url)]

        if markdown is not None:
            boundary = f"nn_gdocs_{uuid.uuid4().hex}"
            body = (
                f"--{boundary}\r\n"
                "Content-Type: application/json; charset=UTF-8\r\n\r\n"
                f"{json.dumps(metadata)}\r\n"
                f"--{boundary}\r\n"
                "Content-Type: text/markdown; charset=UTF-8\r\n\r\n"
                f"{markdown}\r\n"
                f"--{boundary}--\r\n"
            ).encode()
            created = self._request(
                "POST",
                DRIVE_UPLOAD_API,
                params={"uploadType": "multipart", "fields": "id,name,webViewLink"},
                headers={"Content-Type": f"multipart/related; boundary={boundary}"},
                content=body,
            )
        else:
            created = self._request(
                "POST",
                DRIVE_API,
                params={"fields": "id,name,webViewLink"},
                json=metadata,
            )

        doc_id = created["id"]
        return {
            "document_id": doc_id,
            "title": created.get("name", title),
            "url": doc_url(doc_id),
        }

    def batch_update(self, doc_id_or_url: str, payload: dict[str, Any]) -> WriteResult:
        """Send a raw documents.batchUpdate payload."""
        doc_id = extract_doc_id(doc_id_or_url)
        resp = self._request("POST", f"{DOCS_API}/{doc_id}:batchUpdate", json=payload)
        return WriteResult(
            document_id=doc_id,
            url=doc_url(doc_id),
            write_mode=payload.get("writeControl", {}).get("writeMode", "EDIT"),
            revision_id=resp.get("writeControl", {}).get("requiredRevisionId"),
            comment_update_state=resp.get("commentUpdateState"),
            replies=resp.get("replies", []),
        )

    def replace_text(
        self,
        doc_id_or_url: str,
        *,
        find: str,
        replace: str,
        write_mode: WriteMode = "SUGGEST",
        occurrence: int = 1,
        tab_id: str | None = None,
    ) -> WriteResult:
        """Replace text either as a native Suggested Edit (default) or direct Edit."""
        raw = self.get_raw_doc(doc_id_or_url, include_comments=False)
        target = find_text_range(raw, find, occurrence=occurrence, tab_id=tab_id)
        payload = build_replace_requests(
            target,
            replace,
            write_mode=write_mode,
            required_revision_id=raw.get("revisionId"),
        )
        return self.batch_update(doc_id_or_url, payload)

    def insert_after(
        self,
        doc_id_or_url: str,
        *,
        after: str,
        text: str,
        write_mode: WriteMode = "SUGGEST",
        occurrence: int = 1,
        tab_id: str | None = None,
    ) -> WriteResult:
        """Insert text immediately after ``after`` as a Suggested Edit (default) or direct Edit."""
        raw = self.get_raw_doc(doc_id_or_url, include_comments=False)
        anchor = find_text_range(raw, after, occurrence=occurrence, tab_id=tab_id)
        payload = build_insert_after_requests(
            anchor,
            text,
            write_mode=write_mode,
            required_revision_id=raw.get("revisionId"),
        )
        return self.batch_update(doc_id_or_url, payload)

    def append_text(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        write_mode: WriteMode = "EDIT",
        tab_id: str | None = None,
    ) -> WriteResult:
        """Append text to the end of a doc/tab."""
        raw = self.get_raw_doc(doc_id_or_url, include_comments=False)
        end_idx, resolved_tab = body_end_index(raw, tab_id=tab_id)
        loc: dict[str, Any] = {"index": end_idx}
        if resolved_tab:
            loc["tabId"] = resolved_tab
        payload: dict[str, Any] = {
            "requests": [{"insertText": {"location": loc, "text": text}}],
            "writeControl": {"writeMode": write_mode},
        }
        return self.batch_update(doc_id_or_url, payload)

    def link_text(
        self,
        doc_id_or_url: str,
        *,
        text: str,
        url: str,
        occurrence: int = 1,
        tab_id: str | None = None,
    ) -> WriteResult:
        """Turn an existing text span into a clickable hyperlink."""
        raw = self.get_raw_doc(doc_id_or_url, include_comments=False)
        target = find_text_range(raw, text, occurrence=occurrence, tab_id=tab_id)
        return self.batch_update(doc_id_or_url, build_link_requests(target, url))

    def comment(
        self,
        doc_id_or_url: str,
        *,
        quote: str,
        text: str,
        occurrence: int = 1,
        assignee: str | None = None,
        tab_id: str | None = None,
    ) -> WriteResult:
        """Create a native text-anchored inline comment on ``quote``."""
        raw = self.get_raw_doc(doc_id_or_url, include_comments=False)
        anchor = find_text_range(raw, quote, occurrence=occurrence, tab_id=tab_id)
        payload = build_insert_comment_requests(anchor, text, assignee_email=assignee)
        return self.batch_update(doc_id_or_url, payload)

    def reply(
        self,
        doc_id_or_url: str,
        *,
        comment_id: str,
        text: str,
        resolve: bool = False,
        reopen: bool = False,
        assignee: str | None = None,
    ) -> WriteResult:
        """Reply to (and optionally resolve/reopen) an existing comment or suggestion thread."""
        action: Literal["RESOLVE", "REOPEN"] | None = None
        if resolve and reopen:
            raise ValueError("Cannot pass both resolve=True and reopen=True.")
        if resolve:
            action = "RESOLVE"
        elif reopen:
            action = "REOPEN"
        payload = build_reply_comment_requests(
            comment_id, text, action=action, assignee_email=assignee
        )
        return self.batch_update(doc_id_or_url, payload)
